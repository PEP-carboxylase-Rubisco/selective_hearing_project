from pathlib import Path
from urllib.request import urlretrieve
import tarfile

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'thchs30'
ARCHIVE = DATA / 'data_thchs30.tgz'
URL = 'https://www.openslr.org/resources/18/data_thchs30.tgz'

def main():
    DATA.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        print('Downloading the official 6.4 GB archive...')
        urlretrieve(URL, ARCHIVE)
    print('Extracting archive...')
    with tarfile.open(ARCHIVE, 'r:gz') as tar:
        tar.extractall(DATA)
    print(f'Data directory: {DATA}')

if __name__ == '__main__':
    main()
