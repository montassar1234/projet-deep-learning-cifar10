"""Prépare un dataset industriel local déjà téléchargé.

Le script accepte un dossier source contenant un sous-dossier par classe et crée
les dossiers train/val par classe. Cela évite de mettre un dataset volumineux dans Git.
"""
import argparse, random, shutil
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',required=True); p.add_argument('--output',default='data/industrial'); p.add_argument('--val-ratio',type=float,default=.2); args=p.parse_args()
    random.seed(42); source=Path(args.source); output=Path(args.output)
    for cls in [x for x in source.iterdir() if x.is_dir()]:
        images=[x for x in cls.rglob('*') if x.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}]; random.shuffle(images); cut=max(1,int(len(images)*args.val_ratio))
        for split,subset in [('train',images[cut:]),('val',images[:cut])]:
            target=output/split/cls.name; target.mkdir(parents=True,exist_ok=True)
            for image in subset: shutil.copy2(image,target/image.name)
        print(cls.name,len(images))
if __name__=='__main__': main()
