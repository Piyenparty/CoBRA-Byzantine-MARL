package main

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"sync"
	"time"
)

const stage8Version = "cobra-stage8-v1"

type Stage8Payload struct {
	Iteration int             `json:"iteration"`
	Episode   int             `json:"episode"`
	Evidence  json.RawMessage `json:"evidence"`
	Shape     []int           `json:"shape"`
	QTot      []float64       `json:"qtot"`
}

func (p Stage8Payload) validate(iteration int) error {
	if p.Iteration != iteration || p.Episode < 0 || len(p.Shape) != 3 || p.Shape[2] != 1 {
		return errors.New("invalid Stage 8 round or tensor shape")
	}
	size := 1
	for _, n := range p.Shape {
		if n <= 0 || n > 1000000/size {
			return errors.New("invalid Stage 8 tensor size")
		}
		size *= n
	}
	if len(p.QTot) != size {
		return errors.New("invalid Stage 8 tensor size")
	}
	for _, value := range p.QTot {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return errors.New("non-finite Stage 8 aggregate")
		}
	}
	var evidence struct {
		Validation   []json.RawMessage     `json:"validation"`
		Audits       []struct{ Agent int } `json:"audits"`
		Dispositions map[string]string     `json:"dispositions"`
	}
	if err := json.Unmarshal(p.Evidence, &evidence); err != nil {
		return fmt.Errorf("invalid Stage 8 evidence: %w", err)
	}
	if len(evidence.Validation) != 8 || len(evidence.Audits) > 2 || len(evidence.Dispositions) != 8 {
		return errors.New("invalid Stage 8 audit budget or dispositions")
	}
	audited := make(map[int]bool, len(evidence.Audits))
	for _, audit := range evidence.Audits {
		if audit.Agent < 0 || audit.Agent >= 8 || audited[audit.Agent] {
			return errors.New("invalid Stage 8 audit target")
		}
		audited[audit.Agent] = true
	}
	for i := 0; i < 8; i++ {
		digest, err := hex.DecodeString(evidence.Dispositions[strconv.Itoa(i)])
		if err != nil || len(digest) != 32 {
			return errors.New("invalid Stage 8 disposition")
		}
	}
	return nil
}

type Stage8Member struct {
	Address string `json:"address"`
	Key     []byte `json:"key"`
}
type Stage8Config struct {
	Network  string         `json:"network"`
	ID       int            `json:"id"`
	Proposer int            `json:"proposer"`
	Members  []Stage8Member `json:"members"`
	KeyFile  string         `json:"key_file"`
	State    string         `json:"state"`
	Inbox    string         `json:"inbox"`
	Replay   []string       `json:"replay"`
}
type Stage8Signature struct {
	Node      int    `json:"node"`
	Signature []byte `json:"signature"`
}
type Stage8Proposal struct {
	Block    Block           `json:"block"`
	Proposer Stage8Signature `json:"proposer"`
}
type Stage8Certificate struct {
	Proposal Stage8Proposal    `json:"proposal"`
	Votes    []Stage8Signature `json:"votes"`
}
type Stage8State struct {
	Network   string              `json:"network"`
	Member    int                 `json:"member"`
	Genesis   string              `json:"genesis"`
	Votes     map[int]string      `json:"votes"`
	Committed []Stage8Certificate `json:"committed"`
}
type stage8Replica struct {
	mu      sync.Mutex
	config  Stage8Config
	key     ed25519.PrivateKey
	chain   *Blockchain
	state   Stage8State
	replays map[int]Stage8Payload
}

func stage8Message(network, kind string, iteration int, hash []byte) []byte {
	// JSON tuple prevents ambiguity and separates proposer signatures from votes.
	message, _ := json.Marshal([]interface{}{stage8Version, network, kind, iteration, hex.EncodeToString(hash)})
	return message
}

func (r *stage8Replica) sign(kind string, block Block) Stage8Signature {
	return Stage8Signature{r.config.ID, ed25519.Sign(r.key, stage8Message(r.config.Network, kind, block.Data.Iteration, block.Hash))}
}

func (r *stage8Replica) signed(vote Stage8Signature, kind string, block Block) bool {
	if vote.Node < 0 || vote.Node >= len(r.config.Members) {
		return false
	}
	return ed25519.Verify(r.config.Members[vote.Node].Key, stage8Message(r.config.Network, kind, block.Data.Iteration, block.Hash), vote.Signature)
}

func (r *stage8Replica) shapeAndSignature(p Stage8Proposal, expected *Block) error {
	block := p.Block
	if block.Stage8 == nil || !bytes.Equal(expected.Hash, block.PrevBlockHash) ||
		block.Data.Iteration != expected.Data.Iteration+1 || block.Timestamp != 0 ||
		len(block.Data.GlobalW) != 0 || len(block.Data.Deltas) != 0 || len(block.StakeMap) != 0 {
		return errors.New("invalid Stage 8 block header")
	}
	if err := block.Stage8.validate(block.Data.Iteration); err != nil {
		return err
	}
	block.SetHash()
	if !bytes.Equal(block.Hash, p.Block.Hash) || p.Proposer.Node != r.config.Proposer ||
		!r.signed(p.Proposer, "proposal", p.Block) {
		return errors.New("invalid Stage 8 proposal signature or hash")
	}
	return nil
}

func (r *stage8Replica) validateCertificate(cert Stage8Certificate, prev *Block) error {
	if err := r.shapeAndSignature(cert.Proposal, prev); err != nil {
		return err
	}
	if len(cert.Votes) < r.quorum() || len(cert.Votes) > len(r.config.Members) {
		return errors.New("invalid Stage 8 quorum")
	}
	seen := make(map[int]bool, len(cert.Votes))
	for _, vote := range cert.Votes {
		if seen[vote.Node] || !r.signed(vote, "vote", cert.Proposal.Block) {
			return errors.New("invalid or duplicate Stage 8 vote")
		}
		seen[vote.Node] = true
	}
	return nil
}

func (r *stage8Replica) quorum() int { return len(r.config.Members)*2/3 + 1 }

func (r *stage8Replica) localPayload(iteration int) (Stage8Payload, error) {
	if payload, found := r.replays[iteration]; found {
		return payload, nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Second)
	defer cancel()
	args := append(append([]string(nil), r.config.Replay[1:]...), strconv.Itoa(iteration))
	command := exec.CommandContext(ctx, r.config.Replay[0], args...)
	command.Stderr = os.Stderr
	result, err := command.Output()
	if err != nil {
		return Stage8Payload{}, fmt.Errorf("local QMIX replay failed: %w", err)
	}
	var payload Stage8Payload
	if err := json.Unmarshal(result, &payload); err != nil {
		return payload, fmt.Errorf("invalid local QMIX replay output: %w", err)
	}
	if err := payload.validate(iteration); err != nil {
		return payload, err
	}
	r.replays[iteration] = payload
	log.Printf("stage8 replay iteration=%d node=%d pid=%d", iteration, r.config.ID, command.Process.Pid)
	return payload, nil
}

func (r *stage8Replica) replayMatches(block Block) error {
	expected, err := r.localPayload(block.Data.Iteration)
	if err != nil {
		return err
	}
	a, err := json.Marshal(expected)
	if err != nil {
		return err
	}
	b, err := json.Marshal(block.Stage8)
	if err != nil {
		return err
	}
	if !bytes.Equal(a, b) {
		return errors.New("proposal differs from independent Stage 8 replay")
	}
	return nil
}

func (r *stage8Replica) registerBlock(proposal Stage8Proposal) (Stage8Signature, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	block := proposal.Block
	if err := r.shapeAndSignature(proposal, r.chain.getLatestBlock()); err != nil {
		return Stage8Signature{}, err
	}
	hash := hex.EncodeToString(block.Hash)
	if voted, present := r.state.Votes[block.Data.Iteration]; present && voted != hash {
		return Stage8Signature{}, errors.New("already voted for another proposal in this round")
	}
	if err := r.replayMatches(block); err != nil {
		return Stage8Signature{}, err
	}
	if r.state.Votes[block.Data.Iteration] == "" {
		r.state.Votes[block.Data.Iteration] = hash
		if err := saveStage8State(r.config.State, r.state); err != nil {
			// The durable write may have failed after rename. Keep the in-memory lock
			// and terminate before sending any vote or accepting further changes.
			log.Fatalf("Stage 8 vote persistence failed: %v", err)
		}
		log.Printf("stage8 vote iteration=%d node=%d hash=%s", block.Data.Iteration, r.config.ID, hash)
	}
	return r.sign("vote", block), nil
}

func (r *stage8Replica) commit(cert Stage8Certificate) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	block := cert.Proposal.Block
	iteration := block.Data.Iteration
	if iteration >= 0 && iteration < len(r.state.Committed) {
		if bytes.Equal(r.state.Committed[iteration].Proposal.Block.Hash, block.Hash) {
			return nil
		}
		return errors.New("conflicting committed Stage 8 round")
	}
	if err := r.validateCertificate(cert, r.chain.getLatestBlock()); err != nil {
		return err
	}
	if err := r.replayMatches(block); err != nil {
		return err
	}
	r.state.Committed = append(r.state.Committed, cert)
	delete(r.state.Votes, iteration)
	if err := saveStage8State(r.config.State, r.state); err != nil {
		log.Fatalf("Stage 8 commit persistence failed: %v", err)
	}
	r.chain.AddBlockMsg(block)
	delete(r.replays, iteration)
	log.Printf("stage8 commit iteration=%d node=%d votes=%d hash=%x", iteration, r.config.ID, len(cert.Votes), block.Hash)
	return nil
}

func saveStage8State(path string, value Stage8State) error {
	dir := filepath.Dir(path)
	file, err := os.CreateTemp(dir, ".stage8-state-")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	if err := json.NewEncoder(file).Encode(value); err != nil {
		file.Close()
		return err
	}
	if err := file.Sync(); err != nil {
		file.Close()
		return err
	}
	if err := file.Close(); err != nil {
		return err
	}
	if err := os.Rename(file.Name(), path); err != nil {
		return err
	}
	directory, err := os.Open(dir)
	if err != nil {
		return err
	}
	defer directory.Close()
	return directory.Sync()
}

func loadStage8Replica(cfg Stage8Config) (*stage8Replica, error) {
	if cfg.Network == "" || len(cfg.Members) != 8 || cfg.ID < 0 || cfg.ID >= len(cfg.Members) ||
		cfg.Proposer < 0 || cfg.Proposer >= len(cfg.Members) || len(cfg.Replay) == 0 ||
		cfg.KeyFile == "" || cfg.State == "" || cfg.ID == cfg.Proposer && cfg.Inbox == "" {
		return nil, errors.New("invalid Stage 8 configuration")
	}
	addresses := make(map[string]bool, len(cfg.Members))
	keys := make(map[string]bool, len(cfg.Members))
	for _, member := range cfg.Members {
		if member.Address == "" || addresses[member.Address] || len(member.Key) != ed25519.PublicKeySize || keys[string(member.Key)] {
			return nil, errors.New("invalid or duplicate Stage 8 member")
		}
		addresses[member.Address], keys[string(member.Key)] = true, true
	}
	key, err := os.ReadFile(cfg.KeyFile)
	if err != nil {
		return nil, err
	}
	if len(key) != ed25519.PrivateKeySize || !bytes.Equal(ed25519.NewKeyFromSeed(key[:ed25519.SeedSize]), key) ||
		!bytes.Equal(ed25519.PrivateKey(key).Public().(ed25519.PublicKey), cfg.Members[cfg.ID].Key) {
		return nil, errors.New("local Stage 8 signing key does not match member")
	}
	r := &stage8Replica{config: cfg, key: key, chain: NewBlockchain(0), replays: make(map[int]Stage8Payload)}
	memberKeys := make([][]byte, len(cfg.Members))
	for i, member := range cfg.Members {
		memberKeys[i] = member.Key
	}
	wire, _ := json.Marshal([]interface{}{stage8Version, cfg.Network, cfg.Proposer, memberKeys})
	genesis := sha256.Sum256(wire)
	r.chain.getLatestBlock().Hash = genesis[:]
	genesisID := hex.EncodeToString(genesis[:])
	r.state = Stage8State{Network: cfg.Network, Member: cfg.ID, Genesis: genesisID, Votes: make(map[int]string)}
	encoded, err := os.ReadFile(cfg.State)
	if os.IsNotExist(err) {
		return r, nil
	}
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(encoded, &r.state); err != nil {
		return nil, err
	}
	if r.state.Network != cfg.Network || r.state.Member != cfg.ID || r.state.Genesis != genesisID || r.state.Votes == nil {
		return nil, errors.New("Stage 8 durable state belongs to another configuration")
	}
	for _, cert := range r.state.Committed {
		if err := r.validateCertificate(cert, r.chain.getLatestBlock()); err != nil {
			return nil, fmt.Errorf("invalid Stage 8 ledger: %w", err)
		}
		r.chain.AddBlockMsg(cert.Proposal.Block)
	}
	for round, hash := range r.state.Votes {
		decoded, err := hex.DecodeString(hash)
		if round != len(r.state.Committed) || err != nil || len(decoded) != 32 {
			return nil, errors.New("invalid durable Stage 8 vote")
		}
	}
	return r, nil
}
