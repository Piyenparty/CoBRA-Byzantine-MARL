package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
)

// Called only by the copied test build after native ledger operations.
func observeLedger(source string, bc *Blockchain) {
	path := os.Getenv("COBRA_NATIVE_WITNESS")
	if path == "" {
		return
	}
	latest := bc.getLatestBlock()
	hash := sha256.New()
	var encoded [8]byte
	for _, v := range latest.Data.GlobalW {
		binary.LittleEndian.PutUint64(encoded[:], math.Float64bits(v))
		hash.Write(encoded[:])
	}
	row := struct {
		Operation     string `json:"operation"`
		Height        int    `json:"height"`
		Iteration     int    `json:"iteration"`
		BlockHash     string `json:"block_hash"`
		GlobalCount   int    `json:"global_count"`
		GlobalDigest  string `json:"global_f64le_sha256"`
		UpdateCount   int    `json:"update_count"`
		GlobalNonzero bool   `json:"global_nonzero"`
	}{source, len(bc.Blocks) - 1, latest.Data.Iteration, hex.EncodeToString(latest.Hash),
		len(latest.Data.GlobalW), hex.EncodeToString(hash.Sum(nil)), len(latest.Data.Deltas), false}
	for _, v := range latest.Data.GlobalW {
		if v != 0 {
			row.GlobalNonzero = true
			break
		}
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0600)
	if err != nil {
		return
	}
	defer f.Close()
	json.NewEncoder(f).Encode(row)
}
