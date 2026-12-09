"""CPU import probe for the mmlu mode: builds the Halo client venv and imports eval_env.py and exam_qa."""
import subprocess, sys
sys.path.insert(0, "/comp/Eval")
import eval_job as j
v = j.halo_venv()
assert v.wait() == 0, "venv install failed"
r = subprocess.run([str(j.HALO_PY), "-c", "import scripts.environments.inference.eval_env as e; "
                    "from halo.environments.registry import build_environment; "
                    "print('PROBE OK', type(build_environment('exam_qa', {})))"],
                   cwd=j.HALO, env={**__import__('os').environ, "PYTHONPATH": str(j.HALO)})
sys.exit(r.returncode)
