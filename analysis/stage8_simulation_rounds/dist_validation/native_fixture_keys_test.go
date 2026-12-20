package main

import (
	"encoding/json"
	"os"
	"testing"
)

// Generate assets only in a freshly copied, isolated DistSys working directory.
func TestGenerateIsolatedRuntimeAssets(t *testing.T) {
	if os.Getenv("COBRA_NATIVE_GENERATE_KEYS") != "1" {
		t.Skip("set this only within an isolated copy")
	}
	keys := new(PublicKey)
	keys.GenerateKey(153600)
	write := func(path string, count int, row func(i int) PkeyG1) {
		f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		enc := json.NewEncoder(f)
		for i := 0; i < count; i++ {
			if err := enc.Encode(row(i)); err != nil {
				t.Fatal(err)
			}
		}
	}
	write(commitKeyPath, len(keys.PKG1), func(i int) PkeyG1 {
		g1, err := keys.PKG1[i].MarshalBinary()
		if err != nil {
			t.Fatal(err)
		}
		g2, err := keys.PKG2[i].MarshalBinary()
		if err != nil {
			t.Fatal(err)
		}
		return PkeyG1{Id: i, Pkey: g1, Skey: g2}
	})
	write(pKeyG1Path, 8, func(i int) PkeyG1 {
		participant := new(PublicKey)
		private := participant.GenerateClientKey()
		publicBytes, err := participant.PKG1[0].MarshalBinary()
		if err != nil {
			t.Fatal(err)
		}
		privateBytes, err := private.MarshalBinary()
		if err != nil {
			t.Fatal(err)
		}
		return PkeyG1{Id: i, Pkey: publicBytes, Skey: privateBytes}
	})
}
