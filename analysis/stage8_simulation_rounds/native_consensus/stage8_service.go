package main

import (
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net"
	"net/rpc"
	"os"
	"path/filepath"
	"strconv"
	"time"
)

// This RPC allowlist is used by DistSys only in explicit Stage 8 mode.
type Stage8Peer struct{ replica *stage8Replica }

type Stage8Status struct {
	Height  int
	Hash    string
	Episode int
	Shape   []int
	QTot    []float64
	Votes   int
	Pending bool
}

func (peer *Stage8Peer) RegisterBlock(p Stage8Proposal, vote *Stage8Signature) error {
	signed, err := peer.replica.registerBlock(p)
	*vote = signed
	return err
}

func (peer *Stage8Peer) CommitBlock(cert Stage8Certificate, committed *bool) error {
	err := peer.replica.commit(cert)
	*committed = err == nil
	return err
}

func (peer *Stage8Peer) Stage8Status(includeQTot bool, status *Stage8Status) error {
	r := peer.replica
	r.mu.Lock()
	defer r.mu.Unlock()
	head := r.chain.getLatestBlock()
	status.Hash, status.Height = hex.EncodeToString(head.Hash), len(r.state.Committed)
	status.Pending = r.state.Votes[status.Height] != ""
	if head.Stage8 != nil {
		status.Episode, status.Shape = head.Stage8.Episode, head.Stage8.Shape
		if includeQTot {
			status.QTot = head.Stage8.QTot
		}
		status.Votes = len(r.state.Committed[status.Height-1].Votes)
	}
	return nil
}

func stage8Call(address, method string, args, reply interface{}) error {
	conn, err := net.DialTimeout("tcp", address, time.Second)
	if err != nil {
		return err
	}
	defer conn.Close()
	timeout := 3 * time.Second
	if method != "Peer.Stage8Status" {
		timeout = 155 * time.Second
	}
	if err := conn.SetDeadline(time.Now().Add(timeout)); err != nil {
		return err
	}
	return rpc.NewClient(conn).Call(method, args, reply)
}

func (r *stage8Replica) proposal() (Stage8Proposal, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	previous := r.chain.getLatestBlock()
	iteration := previous.Data.Iteration + 1
	receipt, err := os.ReadFile(filepath.Join(r.config.Inbox, strconv.Itoa(iteration)+".json"))
	if err != nil {
		return Stage8Proposal{}, err
	}
	var request struct {
		Episode int `json:"episode"`
	}
	if err := json.Unmarshal(receipt, &request); err != nil {
		return Stage8Proposal{}, err
	}
	payload, err := r.localPayload(iteration)
	if err != nil {
		return Stage8Proposal{}, err
	}
	if request.Episode != payload.Episode {
		return Stage8Proposal{}, errors.New("Stage 8 trigger episode differs from trusted round")
	}
	block := NewBlock(*NewBlockData(iteration, nil, nil), previous.Hash, nil)
	block.Stage8 = &payload
	block.SetHash()
	return Stage8Proposal{*block, r.sign("proposal", *block)}, nil
}

func (r *stage8Replica) collect(proposal Stage8Proposal) []Stage8Signature {
	type reply struct {
		node int
		vote Stage8Signature
		err  error
	}
	votes := make([]Stage8Signature, 0, len(r.config.Members))
	// The existing replay is CPU-intensive. Bound concurrent requests in the proposer.
	const parallel = 3
	for offset := 0; offset < len(r.config.Members); offset += parallel {
		end := offset + parallel
		if end > len(r.config.Members) {
			end = len(r.config.Members)
		}
		replies := make(chan reply, end-offset)
		for id := offset; id < end; id++ {
			go func(id int) {
				var vote Stage8Signature
				err := stage8Call(r.config.Members[id].Address, "Peer.RegisterBlock", proposal, &vote)
				replies <- reply{id, vote, err}
			}(id)
		}
		for id := offset; id < end; id++ {
			result := <-replies
			if result.err == nil && result.node == result.vote.Node && r.signed(result.vote, "vote", proposal.Block) {
				votes = append(votes, result.vote)
			}
		}
	}
	return votes
}

func (r *stage8Replica) deliver() {
	r.mu.Lock()
	certs := append([]Stage8Certificate(nil), r.state.Committed...)
	r.mu.Unlock()
	if len(certs) == 0 {
		return
	}
	for id, member := range r.config.Members {
		if id == r.config.ID {
			continue
		}
		var status Stage8Status
		if err := stage8Call(member.Address, "Peer.Stage8Status", false, &status); err != nil ||
			status.Height < 0 || status.Height >= len(certs) {
			continue
		}
		for _, cert := range certs[status.Height:] {
			var okay bool
			if err := stage8Call(member.Address, "Peer.CommitBlock", cert, &okay); err != nil || !okay {
				break
			}
		}
	}
}

func (r *stage8Replica) runProposer() {
	for {
		r.deliver()
		proposal, err := r.proposal()
		if err == nil {
			votes := r.collect(proposal)
			if len(votes) >= r.quorum() {
				err = r.commit(Stage8Certificate{proposal, votes})
			} else {
				log.Printf("stage8 waiting iteration=%d votes=%d required=%d", proposal.Block.Data.Iteration, len(votes), r.quorum())
			}
		}
		if err != nil && !os.IsNotExist(err) {
			log.Printf("stage8 proposal: %v", err)
		}
		time.Sleep(time.Second)
	}
}

func runStage8DistSys(configPath string) error {
	content, err := os.ReadFile(configPath)
	if err != nil {
		return err
	}
	var cfg Stage8Config
	if err := json.Unmarshal(content, &cfg); err != nil {
		return err
	}
	for _, member := range cfg.Members {
		host, _, err := net.SplitHostPort(member.Address)
		if err != nil || !net.ParseIP(host).IsLoopback() {
			return errors.New("Stage 8 research deployment requires loopback members")
		}
	}
	replica, err := loadStage8Replica(cfg)
	if err != nil {
		return err
	}
	server := rpc.NewServer()
	if err := server.RegisterName("Peer", &Stage8Peer{replica}); err != nil {
		return err
	}
	listener, err := net.Listen("tcp", cfg.Members[cfg.ID].Address)
	if err != nil {
		return err
	}
	defer listener.Close()
	log.Printf("stage8 ready node=%d height=%d", cfg.ID, len(replica.state.Committed))
	if cfg.ID == cfg.Proposer {
		go replica.runProposer()
	}
	for {
		conn, err := listener.Accept()
		if err != nil {
			return fmt.Errorf("Stage 8 accept: %w", err)
		}
		go server.ServeConn(conn)
	}
}
