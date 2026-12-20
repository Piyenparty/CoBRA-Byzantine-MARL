package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net"
	"net/rpc"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

const pilotSize = 8
const pilotEpisode = 4

// Go test-only wire fixture. Python normalizes field names before export.
type PilotEvidence struct {
	Round, Submission, Checkpoint, Replay, Version string
	Validation                                     [][]json.RawMessage
	Bank                                           int
	Cutoff                                         float64
	Audits                                         []PilotAudit
	Dispositions                                   map[string]string
}
type PilotAudit struct {
	Agent                                   int
	DeltaLoss, KeepLoss, ReplaceLoss, Score float64
	Reference                               string
	Alert                                   bool
}
type PilotProposal struct {
	Block    Block
	Evidence PilotEvidence
}
type PilotStatus struct {
	Votes, Height, AggVotes int
	AggDone                 bool
	Hash                    string
}

type PilotGate struct {
	mu                sync.Mutex
	expected          *PilotEvidence
	staged, blockHash string
}

type PilotStockPeer struct {
	*Peer
	registered chan struct{}
}

func (p *PilotStockPeer) RegisterBlock(block Block, reply *Block) error {
	if err := p.Peer.RegisterBlock(block, reply); err != nil {
		return err
	}
	close(p.registered)
	return nil
}

func (p *PilotStockPeer) ProcessVote(vote *VoteMessage, reply *bool) error {
	// The normal-path fixture delivers remote votes only after local receipt.
	select {
	case <-p.registered:
		return p.Peer.ProcessVote(vote, reply)
	case <-time.After(2 * time.Second):
		return fmt.Errorf("test node did not receive the block before its votes")
	}
}

func fixturePayload(e PilotEvidence) ([]float64, error) {
	weights := make([]float64, pilotSize)
	if len(e.Dispositions) != pilotSize {
		return nil, fmt.Errorf("incomplete fixture dispositions")
	}
	for i := range weights {
		digest, err := hex.DecodeString(e.Dispositions[strconv.Itoa(i)])
		if err != nil || len(digest) != sha256.Size {
			return nil, fmt.Errorf("invalid fixture disposition for agent %d", i)
		}
		weights[i] = float64(binary.BigEndian.Uint32(digest[:4]))
	}
	return weights, nil
}

func (g *PilotGate) stage(p PilotProposal) error {
	g.mu.Lock()
	defer g.mu.Unlock()
	if len(p.Evidence.Audits) != 2 || p.Evidence.Audits[0].Agent == p.Evidence.Audits[1].Agent {
		return fmt.Errorf("invalid audit budget")
	}
	weights, err := fixturePayload(p.Evidence)
	if err != nil {
		return err
	}
	expected := NewBlock(*NewBlockData(0, weights, nil), NewGenesisBlock(pilotSize).Hash, nil)
	if !reflect.DeepEqual(p.Block, *expected) && !samePilotBlock(p.Block, *expected) {
		return fmt.Errorf("block differs from replay fixture")
	}
	if g.expected == nil {
		ctx, cancel := context.WithTimeout(context.Background(), 80*time.Second)
		defer cancel()
		command := exec.CommandContext(ctx, os.Getenv("COBRA_PILOT_PYTHON"), os.Getenv("COBRA_PILOT_RUNNER"),
			"--produce-proof", fmt.Sprintf("proof-%d", client.id))
		command.Stderr = os.Stderr
		if os.Getenv("COBRA_PILOT_MISSING_BANK") == "1" {
			command.Env = append(os.Environ(), "COBRA_PILOT_BANK="+filepath.Join(os.Getenv("COBRA_PILOT_OUTPUT"), "missing-bank"))
			command.Args[len(command.Args)-1] = "missing-bank"
		}
		result, err := command.Output()
		if err != nil {
			return fmt.Errorf("local replay failed: %w", err)
		}
		var proof PilotEvidence
		if err := json.Unmarshal(result, &proof); err != nil {
			return fmt.Errorf("decode local replay: %w", err)
		}
		g.expected = &proof
	}
	if !reflect.DeepEqual(p.Evidence, *g.expected) {
		return fmt.Errorf("evidence differs from local independent replay")
	}
	encoded, err := json.Marshal(p.Evidence)
	if err != nil {
		return err
	}
	digest := sha256.Sum256(encoded)
	if g.staged != "" {
		return fmt.Errorf("proposal already staged")
	}
	voteMutex.Lock()
	pendingBlocks[p.Block.Data.Iteration] = p.Block
	voteMutex.Unlock()
	g.blockHash = hex.EncodeToString(p.Block.Hash)
	g.staged = g.blockHash + ":" + hex.EncodeToString(digest[:])
	return nil
}

func samePilotBlock(a, b Block) bool {
	// Gob decodes empty maps/slices as nil or empty. Check the meaningful fields.
	return a.Timestamp == b.Timestamp && a.Data.Iteration == b.Data.Iteration &&
		len(a.Data.Deltas) == 0 && len(b.Data.Deltas) == 0 && len(a.StakeMap) == 0 && len(b.StakeMap) == 0 &&
		reflect.DeepEqual(a.Data.GlobalW, b.Data.GlobalW) && reflect.DeepEqual(a.Hash, b.Hash) &&
		reflect.DeepEqual(a.PrevBlockHash, b.PrevBlockHash)
}

func (g *PilotGate) ProcessVote(v *VoteMessage, reply *bool) error {
	g.mu.Lock()
	ok := g.staged != "" && v.Iteration == 0 && v.SenderID >= 0 && v.SenderID < numberOfNodes && v.BlockHash == g.staged
	g.mu.Unlock()
	if !ok {
		return fmt.Errorf("vote does not match local validated proposal")
	}
	return new(Peer).ProcessVote(v, reply)
}

func (g *PilotGate) RegisterBlock(block Block, reply *Block) error {
	// No automatic vote or timeout commit in this test-only guarded reception.
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.staged == "" || hex.EncodeToString(block.Hash) != g.blockHash {
		return fmt.Errorf("block has not passed local validation")
	}
	*reply = block
	return nil
}

type PilotControl struct{ gate *PilotGate }

func (c *PilotControl) Configure(addresses []string, ok *bool) error {
	if len(addresses) != pilotSize || peerAddresses != nil {
		return fmt.Errorf("bad test membership")
	}
	peers := make(map[int]net.TCPAddr, len(addresses))
	for i, addr := range addresses {
		v, err := net.ResolveTCPAddr("tcp", addr)
		if err != nil {
			return err
		}
		if !v.IP.IsLoopback() {
			return fmt.Errorf("only loopback is allowed")
		}
		peers[i] = *v
	}
	peerAddresses = peers
	if c.gate == nil {
		go aggPBFTWatcher()
	}
	*ok = true
	return nil
}
func (c *PilotControl) Stage(p PilotProposal, ok *bool) error {
	if c.gate == nil {
		return fmt.Errorf("guarded mode required")
	}
	if err := c.gate.stage(p); err != nil {
		return err
	}
	*ok = true
	return nil
}
func (c *PilotControl) Cast(_ bool, ok *bool) error {
	if c.gate == nil {
		return fmt.Errorf("guarded mode required")
	}
	c.gate.mu.Lock()
	id := c.gate.staged
	c.gate.mu.Unlock()
	v := VoteMessage{Iteration: 0, SenderID: client.id, BlockHash: id}
	if err := c.gate.ProcessVote(&v, ok); err != nil {
		return err
	}
	BroadcastVoteMessage(v)
	return nil
}
func (c *PilotControl) Status(_ bool, status *PilotStatus) error {
	aggVoteMu.Lock()
	status.AggVotes = len(aggVotes[pilotEpisode])
	status.AggDone = aggConsensusDone[pilotEpisode]
	aggVoteMu.Unlock()
	voteMutex.Lock()
	status.Votes = len(blockVotes[0])
	voteMutex.Unlock()
	blockChainLock.Lock()
	defer blockChainLock.Unlock()
	status.Height = len(client.bc.Blocks) - 1
	status.Hash = hex.EncodeToString(client.bc.getLatestBlock().Hash)
	return nil
}

func TestPilotPeerProcess(t *testing.T) {
	dir := os.Getenv("COBRA_PILOT_DIR")
	if dir == "" {
		return
	}
	id, err := strconv.Atoi(os.Getenv("COBRA_PILOT_ID"))
	if err != nil || id < 0 || id >= pilotSize {
		t.Fatal("bad child index")
	}
	client = Honest{id: id, bc: NewBlockchain(pilotSize)}
	numberOfNodes, iterationCount = pilotSize, 0
	SECURE_AGG, verifier = false, true
	server := rpc.NewServer()
	control := &PilotControl{}
	if os.Getenv("COBRA_PILOT_GUARDED") == "1" {
		control.gate = &PilotGate{}
		if err := server.RegisterName("Peer", control.gate); err != nil {
			t.Fatal(err)
		}
	} else if err := server.RegisterName("Peer", &PilotStockPeer{Peer: new(Peer), registered: make(chan struct{})}); err != nil {
		t.Fatal(err)
	}
	if err := server.RegisterName("Pilot", control); err != nil {
		t.Fatal(err)
	}
	l, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	addr := filepath.Join(dir, fmt.Sprintf("address-%d", id))
	if err := os.WriteFile(addr+".tmp", []byte(l.Addr().String()), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(addr+".tmp", addr); err != nil {
		t.Fatal(err)
	}
	for {
		conn, err := l.Accept()
		if err != nil {
			t.Fatal(err)
		}
		go server.ServeConn(conn)
	}
}

func pilotCall(addr, method string, input, output interface{}) error {
	conn, err := net.DialTimeout("tcp4", addr, 2*time.Second)
	if err != nil {
		return err
	}
	timeout := 4 * time.Second
	if method == "Pilot.Stage" {
		timeout = 82 * time.Second
	}
	conn.SetDeadline(time.Now().Add(timeout))
	c := rpc.NewClient(conn)
	defer c.Close()
	return c.Call(method, input, output)
}

func startCluster(t *testing.T, dir string, guarded bool, missingBankAt int) []string {
	t.Helper()
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	addresses := make([]string, pilotSize)
	for i := range addresses {
		lf, err := os.Create(filepath.Join(dir, fmt.Sprintf("node-%d.log", i)))
		if err != nil {
			t.Fatal(err)
		}
		child := exec.Command(os.Args[0], "-test.run=^TestPilotPeerProcess$")
		child.Stdout, child.Stderr = lf, lf
		mode := "0"
		if guarded {
			mode = "1"
		}
		child.Env = append(os.Environ(), "COBRA_PILOT_DIR="+dir, "COBRA_PILOT_ID="+strconv.Itoa(i), "COBRA_PILOT_GUARDED="+mode)
		if i == missingBankAt {
			child.Env = append(child.Env, "COBRA_PILOT_MISSING_BANK=1")
		}
		if err := child.Start(); err != nil {
			lf.Close()
			t.Fatal(err)
		}
		lf.Close()
		t.Cleanup(func() { _ = child.Process.Kill(); _ = child.Wait() })
	}
	deadline := time.Now().Add(10 * time.Second)
	for i := range addresses {
		name := filepath.Join(dir, fmt.Sprintf("address-%d", i))
		for {
			b, err := os.ReadFile(name)
			if err == nil {
				addresses[i] = string(b)
				break
			}
			if time.Now().After(deadline) {
				t.Fatalf("peer %d did not start: %v", i, err)
			}
			time.Sleep(20 * time.Millisecond)
		}
	}
	for _, addr := range addresses {
		var ok bool
		if err := pilotCall(addr, "Pilot.Configure", addresses, &ok); err != nil || !ok {
			t.Fatalf("configure: %v", err)
		}
	}
	return addresses
}

func snapshots(t *testing.T, addresses []string, check func(PilotStatus) bool) []PilotStatus {
	t.Helper()
	states := make([]PilotStatus, len(addresses))
	deadline := time.Now().Add(5 * time.Second)
	for {
		ok := true
		for i, addr := range addresses {
			if err := pilotCall(addr, "Pilot.Status", true, &states[i]); err != nil {
				t.Fatalf("peer %d status: %v", i, err)
			}
			ok = ok && check(states[i])
		}
		if ok {
			return states
		}
		if time.Now().After(deadline) {
			t.Fatalf("unexpected chain states: %+v", states)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func TestPilotEightNodeIntegration(t *testing.T) {
	root, proofs := os.Getenv("COBRA_PILOT_OUTPUT"), os.Getenv("COBRA_PILOT_PROOFS")
	if root == "" || proofs == "" {
		t.Skip("requires test output and independent proof directories")
	}
	var evidence PilotEvidence
	b, err := os.ReadFile(filepath.Join(proofs, "miner.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &evidence); err != nil {
		t.Fatal(err)
	}
	weights, err := fixturePayload(evidence)
	if err != nil {
		t.Fatal(err)
	}
	block := NewBlock(*NewBlockData(0, weights, nil), NewGenesisBlock(pilotSize).Hash, nil)
	hash := hex.EncodeToString(block.Hash)
	out := make(map[string]interface{})
	t.Run("stock_receiver_and_vote", func(t *testing.T) {
		addresses := startCluster(t, filepath.Join(root, "stock"), false, -1)
		out["qtot_consensus"] = snapshots(t, addresses, func(s PilotStatus) bool {
			return s.AggVotes >= 6 && s.AggDone && s.Votes == 0 && s.Height == 0
		})
		var confirmation struct{ Episode int }
		deadline := time.Now().Add(time.Second)
		for {
			data, err := os.ReadFile(filepath.Join(root, "mailbox", "qtot_consensus.json"))
			if err == nil && json.Unmarshal(data, &confirmation) == nil && confirmation.Episode == pilotEpisode {
				break
			}
			if time.Now().After(deadline) {
				t.Fatal("missing Q_tot mailbox confirmation")
			}
			time.Sleep(10 * time.Millisecond)
		}
		out["qtot_mailbox_episode"] = confirmation.Episode
		var wg sync.WaitGroup
		errs := make(chan error, pilotSize)
		for _, addr := range addresses {
			wg.Add(1)
			go func(addr string) {
				defer wg.Done()
				var reply Block
				errs <- pilotCall(addr, "Peer.RegisterBlock", *block, &reply)
			}(addr)
		}
		wg.Wait()
		close(errs)
		for err := range errs {
			if err != nil {
				t.Fatal(err)
			}
		}
		out["stock_committed"] = snapshots(t, addresses, func(s PilotStatus) bool { return s.Votes >= 6 && s.Height == 1 && s.Hash == hash })
	})
	t.Run("with_audit_admission", func(t *testing.T) {
		addresses := startCluster(t, filepath.Join(root, "guarded"), true, -1)
		p := PilotProposal{Block: *block, Evidence: evidence}
		changed := append([]float64(nil), weights...)
		changed[0]++
		wrong := *NewBlock(*NewBlockData(0, changed, nil), NewGenesisBlock(pilotSize).Hash, nil)
		for _, addr := range addresses {
			var ok bool
			if err := pilotCall(addr, "Pilot.Stage", PilotProposal{Block: *block}, &ok); err == nil || !strings.Contains(err.Error(), "invalid audit budget") {
				t.Fatalf("missing evidence: unexpected response: %v", err)
			}
			if err := pilotCall(addr, "Pilot.Stage", PilotProposal{Block: wrong, Evidence: evidence}, &ok); err == nil || !strings.Contains(err.Error(), "block differs from replay fixture") {
				t.Fatalf("nonconforming block: unexpected response: %v", err)
			}
		}
		out["invalid_inputs"] = snapshots(t, addresses, func(s PilotStatus) bool { return s.Votes == 0 && s.Height == 0 })
		altered := evidence
		altered.Audits = append([]PilotAudit(nil), evidence.Audits...)
		altered.Audits[0].DeltaLoss += 1
		// Limit the number of concurrent CPU replay workers. Each Go peer invokes its own.
		for start := 0; start < len(addresses); start += 3 {
			end := start + 3
			if end > len(addresses) {
				end = len(addresses)
			}
			batch := addresses[start:end]
			responses := make(chan error, len(batch))
			for _, addr := range batch {
				go func(addr string) {
					var ok bool
					responses <- pilotCall(addr, "Pilot.Stage", PilotProposal{Block: *block, Evidence: altered}, &ok)
				}(addr)
			}
			for range batch {
				if err := <-responses; err == nil || !strings.Contains(err.Error(), "evidence differs from local independent replay") {
					t.Fatalf("changed evidence: unexpected response: %v", err)
				}
			}
		}
		for _, addr := range addresses {
			var ok bool
			if err := pilotCall(addr, "Pilot.Cast", true, &ok); err == nil || !strings.Contains(err.Error(), "vote does not match local validated proposal") {
				t.Fatalf("vote without admission: unexpected response: %v", err)
			}
		}
		out["replay_mismatch"] = snapshots(t, addresses, func(s PilotStatus) bool { return s.Votes == 0 && s.Height == 0 })
		for _, addr := range addresses {
			var ok bool
			if err := pilotCall(addr, "Pilot.Stage", p, &ok); err != nil || !ok {
				t.Fatalf("stage: %v", err)
			}
		}
		for _, addr := range addresses[:5] {
			var ok bool
			if err := pilotCall(addr, "Pilot.Cast", true, &ok); err != nil || !ok {
				t.Fatalf("cast: %v", err)
			}
		}
		out["five_votes"] = snapshots(t, addresses, func(s PilotStatus) bool { return s.Votes == 5 && s.Height == 0 })
		var ok bool
		if err := pilotCall(addresses[5], "Pilot.Cast", true, &ok); err != nil || !ok {
			t.Fatalf("sixth vote: %v", err)
		}
		out["six_votes"] = snapshots(t, addresses, func(s PilotStatus) bool { return s.Votes == 6 && s.Height == 1 && s.Hash == hash })
	})
	t.Run("missing_replay_bank", func(t *testing.T) {
		addresses := startCluster(t, filepath.Join(root, "missing-bank-peers"), true, 0)
		var ok bool
		p := PilotProposal{Block: *block, Evidence: evidence}
		if err := pilotCall(addresses[0], "Pilot.Stage", p, &ok); err == nil || !strings.Contains(err.Error(), "local replay failed") {
			t.Fatalf("missing local replay bank: unexpected response: %v", err)
		}
		if err := pilotCall(addresses[0], "Pilot.Cast", true, &ok); err == nil || !strings.Contains(err.Error(), "vote does not match local validated proposal") {
			t.Fatalf("vote without local replay bank: unexpected response: %v", err)
		}
		out["missing_replay_bank"] = snapshots(t, addresses, func(s PilotStatus) bool { return s.Votes == 0 && s.Height == 0 })
	})
	if t.Failed() {
		return
	}
	result, err := json.MarshalIndent(out, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "RESULTS.json"), append(result, '\n'), 0600); err != nil {
		t.Fatal(err)
	}
}
