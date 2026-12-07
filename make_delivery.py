"""Package code and evidence without local environments or upstream model weights."""
from pathlib import Path
import json
import zipfile


def main() -> None:
    root=Path(__file__).resolve().parent
    report=root/'outputs/report/summary.json'
    if not report.exists():
        raise FileNotFoundError('Complete experiments and report before packaging')
    json.loads(report.read_text())
    destination=root.parent/'pusht-policy-benchmark-delivery.zip'
    paths=[]
    for pattern in ['*.py','*.md','*.txt','.gitignore','tests/*.py','outputs/**/*']:
        for p in root.glob(pattern):
            if p.is_file() and '__pycache__' not in p.parts and 'smoke_100' not in p.parts:
                paths.append(p)
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(paths)):
            archive.write(path,Path(root.name)/path.relative_to(root))
        for name in ['source.json','README.md']:
            p=root/'models/diffusion_pusht'/name
            if p.exists():
                archive.write(p,Path(root.name)/'provenance'/f'official_model_{name}')
    print('Delivery:',destination,'bytes:',destination.stat().st_size)


if __name__=='__main__':
    main()
