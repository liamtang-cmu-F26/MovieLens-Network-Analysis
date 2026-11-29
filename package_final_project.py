"""Package Git-visible source, documentation and results; exclude local data/cache."""
from pathlib import Path
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parent
DEST=ROOT.parent/'Final Project Deliverables'/'team_11_project_code.zip'


def main():
    files=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT).decode('utf-8').split('\0')
    DEST.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(DEST,'w',zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(set(files)):
            if not name or not (ROOT/name).is_file():
                continue
            assert not name.startswith(('.venv/','ml-1m/','.git/'))
            assert 'embedding_cache/' not in name and not name.endswith('.dat')
            archive.write(ROOT/name,name)
    with zipfile.ZipFile(DEST) as archive:
        assert archive.testzip() is None
        assert {'README.md','run_final_experiments.py','docs/FINAL_EXPERIMENTS.md',
                'outputs/milestone2/final/independent_verification.json'} <= set(archive.namelist())
        print(f'{DEST}: {len(archive.namelist())} files, {DEST.stat().st_size:,} bytes; integrity verified')


if __name__=='__main__':
    main()
