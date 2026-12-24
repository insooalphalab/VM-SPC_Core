"""매일 도는 코드가 모두 불러와지는지 — 모듈마다 새 파이썬으로(폴더마다 같은 이름 파일이 있어도 섞이지 않게)."""
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIRS = ("core", "vm_predict", "vm_spc", "pair_spc", "dart_events", "stock_track", "scenario", "reports")


def load(f: Path) -> str:
    code = ("import sys, importlib.util as u; sys.path.insert(0, sys.argv[2]); "
            "s = u.spec_from_file_location('m_under_test', sys.argv[1]); m = u.module_from_spec(s); sys.modules['m_under_test'] = m; s.loader.exec_module(m)")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", code, str(f), str(f.parent)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=300)
    return "" if r.returncode == 0 else f"{f.relative_to(ROOT)}: {r.stderr.strip().splitlines()[-1]}"


class Imports(unittest.TestCase):
    def test_every_module_loads(self):
        files = [f for d in DIRS if (ROOT / d).is_dir() for f in sorted((ROOT / d).glob("*.py")) if f.name != "__init__.py"]
        with ThreadPoolExecutor(6) as ex:
            bad = [x for x in ex.map(load, files) if x]
        self.assertGreater(len(files), 10)
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
