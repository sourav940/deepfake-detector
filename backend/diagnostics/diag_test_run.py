import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time
from core.pipeline import DeepfakePipeline

t0 = time.time()
p = DeepfakePipeline()
print(f"Pipeline init: {time.time()-t0:.2f}s")
t1 = time.time()
res = p.run("eval_data/fake/sdfvd/vs1.mp4")
print(f"Run 1 vs1.mp4: {time.time()-t1:.2f}s, verdict={res['verdict']}, score={res['score']}")
