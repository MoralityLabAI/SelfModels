
import sys, json
sys.path.insert(0, "C:/Users/patri/Documents/GitHub/MoralityLabAI/SelfModels/research/prime_agent_self_model/src")
from selfmodel.self_model import SessionSelf
db = "C:/Users/patri/Documents/GitHub/MoralityLabAI/SelfModels/research/prime_agent_self_model/runs/session-self.sqlite3"
ss = SessionSelf(db, run_id="prime-agent-self-01")
rep = ss.spine_report()
states = {c: s.state.value for c, s in ss.automaton.commitments.items()}
w = ss.welfare_replay().as_dict()
out = {"commits": rep["commits"], "chain_ok": rep["chain_ok"], "head": rep["head"][:16],
       "automaton": states, "welfare": w, "turns_replayed": True}
print(json.dumps(out))
