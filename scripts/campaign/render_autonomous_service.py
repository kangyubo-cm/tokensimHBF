"""Render a reviewable systemd --user unit; never installs or enables it."""
from __future__ import annotations
import argparse
from pathlib import Path

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument("--control-release",type=Path,required=True)
 parser.add_argument("--python",type=Path,required=True)
 parser.add_argument("--config",type=Path,required=True)
 parser.add_argument("--out",type=Path,required=True)
 args=parser.parse_args()
 release=args.control_release.resolve(strict=True)
 python=args.python.resolve(strict=True)
 config=args.config.resolve(strict=True)
 if args.out.exists():raise FileExistsError(args.out)
 template=(release/"research/hbf_campaign/systemd/hbf-arch-autonomous.service.template").read_text()
 mapping={"__CONTROL_RELEASE__":str(release),"__PYTHON__":str(python),
          "__CONFIG__":str(config)}
 for token,value in mapping.items():
  if template.count(token)<1:raise ValueError(f"unit template lacks {token}")
  template=template.replace(token,value)
 args.out.parent.mkdir(parents=True,exist_ok=True)
 args.out.write_text(template)
 print(args.out)
if __name__=="__main__":main()
