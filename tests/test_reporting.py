import json
import unittest
from pathlib import Path

from analysis.metrics import drift, episode
from analysis.stats import decide, estimates, paired


class ReportContract(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(Path("campaign/small.json").read_bytes())

    def test_conditional_denominators_and_dynamic_slo(self):
        self.cfg["output_cap"] = 5
        self.cfg["slo_ms"]["interactive"]["ttft"] = 1
        def turn(n,a):
            return dict(verified=n,accepted=a,proposals=[1]*n,truncated=0,draft_s=.01,verify_s=.02)
        r = dict(tokens=[1]*5,arrival_s=[.01,.02,.03,.04,.05],dispatch=0,arrived=0,end=.05,
                 rounds=[turn(1,0),turn(3,2)],peak_allocated=1)
        e = episode(("closed","lookup",0,None),[r],self.cfg)
        self.assertEqual(e["interactive_goodput"],0)
        self.assertGreater(e["batch_goodput"],0)
        s = e["speculation"]
        self.assertEqual(s["mean_accepted_length"],1)
        self.assertEqual([p["conditional_acceptance"] for p in s["positions"]],[.5,1,0])
        self.assertAlmostEqual(s["draft_share"],1/3)
        self.assertAlmostEqual(drift([0,.001,.002,.003,.004])[0],1000)
        self.assertEqual(drift([1]),[None]*4)
        r["rounds"][1]["truncated"] = 1
        with self.assertRaisesRegex(ValueError,"residual"):
            episode(("closed","lookup",0,None),[r],self.cfg)

    def test_decision_can_recognize_a_supported_candidate(self):
        cfg = self.cfg
        cfg["scope"]["repeat_unit"] = "independent_sitting"
        cfg["arms"] = ["ar","lookup"]
        cfg["statistics"]["bootstrap_draws"] = 100
        episodes = []
        for rep in range(8):
            for arm in cfg["arms"]:
                fast = arm=="lookup"
                ms = 5 if fast else 10
                episodes.append(dict(arm=arm,phase="closed",repeat=rep,rate=None,sitting=f"{arm}-{rep}",
                        tokens_s=1000/ms,tpot_p50_ms=ms,tpot_p95_ms=ms,ttft_p50_ms=10,ttft_p95_ms=10,
                        peak_allocated_bytes=10,ar_step_s=None if fast else .01,interactive_goodput=1,batch_goodput=1,
                        speculation=dict(rounds=5,draft_s=.01,verify_s=.04,mean_accepted_length=1,
                                         acceptance=.5,draft_share=.2) if fast else None))
        pairs = paired(episodes,cfg)
        self.assertEqual(pairs[0]["throughput_ratio"],2)
        self.assertEqual(pairs[0]["tpot_reduction"],.5)
        self.assertAlmostEqual(pairs[0]["speed_model"]["predicted_speedup"],2)
        absolute,effects = estimates(episodes,pairs,cfg)
        self.assertEqual(decide(True,episodes,pairs,effects,absolute,cfg)[0],"lookup")
        self.assertEqual(decide(False,episodes,pairs,effects,absolute,cfg)[0],"insufficient evidence")
        cfg["scope"]["repeat_unit"] = "same_process"
        self.assertEqual(decide(True,episodes,pairs,effects,absolute,cfg)[0],"insufficient evidence")


if __name__ == "__main__":
    unittest.main()
