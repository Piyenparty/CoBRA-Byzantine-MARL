"""Query upstream history for dependencies using pre-rename import paths."""
import json
import urllib.request
import sys

for repo in ("dedis/kyber", "dedis/fixbuf", "dedis/protobuf"):
    url = ("https://api.github.com/repos/" + repo
           + "/commits?until=" + (sys.argv[1] if len(sys.argv) > 1 else "2018-08-01")
           + "T00:00:00Z&per_page=1")
    request = urllib.request.Request(url, headers={"User-Agent": "CoBRA-environment-setup"})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = json.load(response)
    print(repo, data[0]["sha"], data[0]["commit"]["committer"]["date"], flush=True)
