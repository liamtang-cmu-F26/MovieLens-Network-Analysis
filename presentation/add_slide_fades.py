"""Add click-controlled native Fade transitions without changing content/media.

Uses the standard PresentationML transition markup documented by Microsoft:
https://learn.microsoft.com/en-us/openspecs/office_standards/ms-pptx/99b95b35-568a-4652-9cba-df3d1175952f
"""
import argparse
import re
from pathlib import Path
import zipfile
import xml.etree.ElementTree as E


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    assert args.source.resolve()!=args.destination.resolve()
    count=0
    with zipfile.ZipFile(args.source) as source,zipfile.ZipFile(args.destination,'w',zipfile.ZIP_DEFLATED) as dest:
        for item in source.infolist():
            content=source.read(item.filename)
            if re.fullmatch(r'ppt/slides/slide\d+\.xml',item.filename):
                # Preserve all original namespace prefixes and extension markup.
                text=content.decode('utf-8')
                assert '<p:transition' not in text
                transition='<p:transition spd="fast" advClick="1"><p:fade/></p:transition>'
                tail_start=text.index('</p:cSld>')+len('</p:cSld>')
                match=re.search(r'<p:(timing|extLst)\b',text[tail_start:])
                index=tail_start+match.start() if match else text.rfind('</p:sld>')
                assert index>=0
                text=text[:index]+transition+text[index:]
                E.fromstring(text)
                content=text.encode('utf-8');count+=1
            dest.writestr(item,content)
    assert count==14
    print(f'Added native Fade transitions to {count} slides; click-controlled, no automatic advance.')


if __name__=='__main__':main()
