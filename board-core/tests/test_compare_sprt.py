"""Harness contract tests. Fake UCI engines/runner never search or play games."""
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "tools/compare-sprt.sh"
BOARD = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR'
OPTIONS = ('option name Threads type spin default 1 min 1 max 8\n'
           'option name Hash type spin default 32 min 2 max 128\n')


class HarnessTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='sprt harness ')
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.a = self.engine('candidate one', OPTIONS)
        self.b = self.engine('baseline two', OPTIONS)
        self.book = self.tmp / 'opening book.epd'
        self.book.write_text(f'{BOARD} w KQkq -\n{BOARD} b KQkq -\n')
        self.runner = self.tmp / 'fake fastchess'
        self.runner.write_text('''#!/bin/sh
if [ "$1" = -version ]; then echo 'stub v1; not real fastchess'; exit 0; fi
printf '%s\\n' "$@" > runner-args
exit 0
''')
        self.runner.chmod(0o755)
        self.out = self.tmp / 'new isolated run'

    def engine(self, name, options):
        path = self.tmp / name
        # A go command, or any command other than uci/quit, fails the test.
        path.write_text(f'''#!/bin/sh
read -r cmd && [ "$cmd" = uci ] || exit 3
cat <<'UCI'
id name {name}
{options}uciok
UCI
read -r cmd && [ "$cmd" = quit ] || exit 4
''')
        path.chmod(0o755)
        return path

    def invoke(self, *args, book=None, pairs=2, rc=0):
        p = subprocess.run([str(SCRIPT), '--candidate', str(self.a), '--baseline', str(self.b),
                            '--book', str(book or self.book), '--pairs', str(pairs), '--fastchess',
                            str(self.runner), *map(str, args)], text=True, capture_output=True, timeout=10)
        self.assertEqual(p.returncode, rc, p.stdout + p.stderr)
        return p.stdout + p.stderr

    def test_default_is_paired_preview_and_no_files(self):
        before = set(self.tmp.iterdir())
        result = self.invoke('--out', self.out)
        self.assertIn('DRY RUN', result)
        self.assertIn('stub v1', result)
        self.assertIn('cmd=./candidate name=candidate -engine cmd=./baseline', result)
        self.assertIn('option.Threads=1 option.Hash=16', result)
        self.assertIn('-rounds 2 -games 2 -concurrency 1', result)
        self.assertIn('format=epd order=sequential -sprt elo0=0 elo1=3', result)
        self.assertEqual(result.count('sha256:'), 4)
        self.assertEqual(before, set(self.tmp.iterdir()))

    def test_snapshots_and_does_not_overwrite(self):
        self.invoke('--run', '--out', self.out, '--tc', '15+0.25', '--threads', 2, '--hash', 64)
        args = (self.out / 'runner-args').read_text().splitlines()
        for flag in ('tc=15+0.25', 'option.Threads=2', 'option.Hash=64', 'restart=on', 'file=games.pgn'):
            self.assertIn(flag, args)
        self.assertEqual((self.out / 'candidate').read_bytes(), self.a.read_bytes())
        subprocess.run(['sha256sum', '--check', 'SHA256SUMS'], check=True, cwd=self.out, capture_output=True)
        self.assertTrue((self.out / 'match.log').is_file())
        self.assertIn('already exists', self.invoke('--run', '--out', self.out, rc=2))

    def test_preflight_rejects_bad_book_pair_cap_and_flags(self):
        self.assertIn('need 3', self.invoke(pairs=3, rc=2))
        self.assertIn('positive integer', self.invoke(pairs='0', rc=2))
        self.assertIn('--tc requires', self.invoke('--tc', '0+0', rc=2))
        self.assertIn('duplicate --pairs', self.invoke('--pairs', 1, rc=2))
        self.assertIn('choose one execution mode', self.invoke('--run', '--dry-run', rc=2))
        self.assertIn('requires --out', self.invoke('--run', rc=2))
        self.book.write_text(f'{BOARD} w KQkq -\n{BOARD} w KQkq - id "repeated";\n')
        self.assertIn('duplicate opening', self.invoke(rc=2))
        self.book.write_text('e2e4 e7e5\n')
        self.assertIn('invalid EPD', self.invoke(pairs=1, rc=2))

    def test_capabilities_and_identical_build_guard(self):
        self.assertIn('outside advertised range', self.invoke('--hash', 129, rc=2))
        self.b = self.engine('fixed', '')
        self.assertIn('only one build', self.invoke(rc=2))
        self.a = self.engine('other fixed', '')
        self.assertIn('compiled defaults, not enforced', self.invoke())
        self.assertIn('not configurable', self.invoke('--threads', 1, rc=2))
        self.a = self.b
        self.assertIn('identical build hashes', self.invoke())
        self.assertIn('identical builds: refusing', self.invoke('--out', self.out, '--run', rc=2))
        self.assertFalse(self.out.exists())

    def test_runner_failure_retains_evidence_and_returns_failure(self):
        with self.runner.open('r+') as f:
            text = f.read().replace('exit 0\n', 'exit 7\n')
            f.seek(0); f.write(text); f.truncate()
        self.invoke('--run', '--out', self.out, rc=7)
        self.assertTrue((self.out / 'manifest.txt').is_file())
        self.assertTrue((self.out / 'match.log').is_file())


if __name__ == '__main__':
    unittest.main()
