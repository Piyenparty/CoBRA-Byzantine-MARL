"""Build a private DistSys source copy with opt-in Stage 8 consensus."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess


HERE = Path(__file__).resolve().parent


def change(path, old, new):
    text = path.read_bytes()
    old, new = old.encode(), new.encode()
    if text.count(old) != 1:
        raise ValueError(f"{path.name} does not match the supported DistSys layout")
    path.write_bytes(text.replace(old, new))


def build(source, target):
    target.mkdir(mode=0o700)
    package = target / "DistSys"
    package.mkdir()
    originals = {}
    for path in sorted((source / "DistSys").glob("*.go")):
        if path.name.endswith("_test.go"):
            continue
        originals[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        shutil.copyfile(path, package / path.name)
    for name in ("go.mod", "go.sum", "compatible.mod", "compatible.sum"):
        shutil.copyfile(source / name, target / name)
    for name in ("stage8_consensus.go", "stage8_service.go"):
        shutil.copyfile(HERE / name, package / name)
    main = package / "main.go"
    change(main, "flag.Parse()", '''stage8Config := flag.String("stage8-config", "", "Opt into a Stage 8 consensus network")
	flag.Parse()
	if *stage8Config != "" {
		if err := runStage8DistSys(*stage8Config); err != nil {
			log.Fatal(err)
		}
		return
	}''')
    change(main, "func (s *Peer) RegisterBlock(block Block, returnBlock *Block) error {",
           '''func (s *Peer) RegisterBlock(block Block, returnBlock *Block) error {
	if block.Stage8 != nil {
		return errors.New("Stage 8 blocks require a Stage 8 network")
	}''')
    block = package / "block.go"
    change(block, '"crypto/sha256"', '"crypto/sha256"\n\t"encoding/json"')
    change(block, "StakeMap\t  map[int]int", "StakeMap\t  map[int]int\n\tStage8 *Stage8Payload")
    change(block, "func (b *Block) SetHash() {", '''func (b *Block) SetHash() {
	if b.Stage8 != nil {
		encoded, err := json.Marshal([]interface{}{stage8Version, b.PrevBlockHash, b.Stage8})
		if err != nil {
			b.Hash = nil
			return
		}
		hash := sha256.Sum256(encoded)
		b.Hash = hash[:]
		return
	}''')
    change(block, "&Block{blockTime, data, prevBlockHash, []byte{}, stakeMap}",
           "&Block{Timestamp: blockTime, Data: data, PrevBlockHash: prevBlockHash, StakeMap: stakeMap}")
    change(block, "&Block{0, genesisBlockData, []byte{}, []byte{}, map[int]int{}}",
           "&Block{Data: genesisBlockData, PrevBlockHash: []byte{}, StakeMap: map[int]int{}}")
    chain = package / "blockchain.go"
    change(chain, '''StakeMap: newBlock.StakeMap}

	bc.Blocks = append(bc.Blocks, appendBlock)
	bc.pruneOldBlocks()''', '''StakeMap: newBlock.StakeMap,
		Stage8: newBlock.Stage8}

	bc.Blocks = append(bc.Blocks, appendBlock)
	if newBlock.Stage8 == nil {
		bc.pruneOldBlocks()
	}''')
    subprocess.run(["go", "build", "-buildvcs=false", "-mod=readonly", "-modfile=compatible.mod",
                    "-o", str(target / "DistSys-stage8"), "./DistSys"],
                   cwd=target, check=True, timeout=150)
    return originals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    args = parser.parse_args()
    build(args.source.resolve(), args.target.resolve())
