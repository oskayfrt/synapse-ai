import argparse,hashlib
from .common import *
def main():
    p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--version',required=True);a=p.parse_args();folder=(ART/'runs'/a.run).resolve()
    if not folder.is_relative_to((ART/'runs').resolve()): p.error('Invalid run path')
    r=read(folder/'result.json')
    if r['smoke']: p.error('Smoke artifacts cannot be activated')
    save(ART/f"{r['config']['name']}.json",dict(checkpoint=(folder/'model.pt').relative_to(ART).as_posix(),version=a.version))
if __name__=='__main__': main()
