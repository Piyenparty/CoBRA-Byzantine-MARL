package main

import (
	"bytes"
	"crypto/ed25519"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestStage8LegacyGenesis(t *testing.T) {
	hash := hex.EncodeToString(NewGenesisBlock(153600).Hash)
	const archivedHash = "2ba81c137511b7f9d390f2cb50213b6e2d8d418b6d72023b53a9d0c136310792"
	if hash != archivedHash {
		t.Fatalf("legacy DistSys genesis hash changed: %s", hash)
	}
}

func TestStage8Validation(t *testing.T) {
	dir := t.TempDir()
	members, keys := make([]Stage8Member, 8), make([]ed25519.PrivateKey, 8)
	for i := range members {
		public, private, err := ed25519.GenerateKey(nil)
		if err != nil {
			t.Fatal(err)
		}
		members[i] = Stage8Member{fmt.Sprintf("127.0.0.1:%d", 18000+i), public}
		keys[i] = private
	}
	keyFile := filepath.Join(dir, "local.key")
	if err := os.WriteFile(keyFile, keys[0], 0600); err != nil {
		t.Fatal(err)
	}
	config := Stage8Config{Network: "defensive-unit-test", Members: members, KeyFile: keyFile, Inbox: dir,
		State: filepath.Join(dir, "state.json"), Replay: []string{"/bin/false"}}
	replica, err := loadStage8Replica(config)
	if err != nil {
		t.Fatal(err)
	}
	dispositions := map[string]string{}
	for i := range members {
		dispositions[fmt.Sprint(i)] = strings.Repeat("ab", 32)
	}
	evidence, err := json.Marshal(map[string]interface{}{"audits": []map[string]int{{"agent": 1}, {"agent": 2}},
		"validation": [8]int{}, "dispositions": dispositions})
	if err != nil {
		t.Fatal(err)
	}
	expected := Stage8Payload{Iteration: 0, Episode: 1, Shape: []int{1, 1, 1}, QTot: []float64{0.25}, Evidence: evidence}
	replica.replays[0] = expected
	makeProposal := func(payload Stage8Payload) Stage8Proposal {
		b := NewBlock(*NewBlockData(0, nil, nil), replica.chain.getLatestBlock().Hash, nil)
		b.Stage8 = &payload
		b.SetHash()
		return Stage8Proposal{*b, replica.sign("proposal", *b)}
	}
	p := makeProposal(expected)
	mismatch := expected
	mismatch.QTot = []float64{0.5}
	if _, err := replica.registerBlock(makeProposal(mismatch)); err == nil || !strings.Contains(err.Error(), "independent Stage 8 replay") {
		t.Fatalf("changed mixer output passed validation: %v", err)
	}
	missing := expected
	missing.Evidence = nil
	if _, err := replica.registerBlock(makeProposal(missing)); err == nil {
		t.Fatal("missing evidence passed validation")
	}
	wrongBudget, err := json.Marshal(map[string]interface{}{"audits": []map[string]int{{"agent": 1}, {"agent": 2}, {"agent": 3}},
		"validation": [8]int{}, "dispositions": dispositions})
	if err != nil {
		t.Fatal(err)
	}
	excess := expected
	excess.Evidence = wrongBudget
	if _, err := replica.registerBlock(makeProposal(excess)); err == nil {
		t.Fatal("more than two audits passed validation")
	}
	vote, err := replica.registerBlock(p)
	if err != nil {
		t.Fatal(err)
	}
	votes := []Stage8Signature{vote}
	for i := 1; i < 6; i++ {
		message := stage8Message(config.Network, "vote", 0, p.Block.Hash)
		votes = append(votes, Stage8Signature{i, ed25519.Sign(keys[i], message)})
	}
	if err := replica.commit(Stage8Certificate{p, votes[:5]}); err == nil {
		t.Fatal("five votes unexpectedly committed")
	}
	if err := replica.commit(Stage8Certificate{p, append(append([]Stage8Signature(nil), votes[:5]...), votes[0])}); err == nil {
		t.Fatal("duplicate member unexpectedly counted toward quorum")
	}
	if err := replica.commit(Stage8Certificate{p, votes}); err != nil {
		t.Fatal(err)
	}
	reloaded, err := loadStage8Replica(config)
	if err != nil {
		t.Fatal(err)
	}
	head := reloaded.chain.getLatestBlock()
	if len(reloaded.chain.Blocks) != 2 || !bytes.Equal(head.Hash, p.Block.Hash) || head.Stage8.QTot[0] != 0.25 {
		t.Fatal("durable ledger did not reload the committed aggregate")
	}
}

func TestStage8StatusClient(t *testing.T) {
	address := os.Getenv("COBRA_STAGE8_STATUS")
	if address == "" {
		t.Skip("only used by the native eight-node smoke test")
	}
	var reply Stage8Status
	if err := stage8Call(address, "Peer.Stage8Status", true, &reply); err != nil {
		t.Fatal(err)
	}
	result, err := json.Marshal(reply)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Printf("STAGE8_STATUS %s\n", result)
}
