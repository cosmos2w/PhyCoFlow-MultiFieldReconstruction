"""Qualify the completed five-source report without changing its numeric outcomes."""
import argparse
import hashlib
import html
import json
import re
import shutil
from pathlib import Path
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Table, TableStyle, KeepTogether, Spacer


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',required=True,type=Path); ap.add_argument('--output',required=True,type=Path)
    a=ap.parse_args(); src,out=a.source,a.output
    if out.exists() and any(out.iterdir()): raise FileExistsError('Preserve existing reports')
    receipt=json.loads((src/'receipt.json').read_text())
    assert sha(src/'manuscript.pdf')==receipt['pdf_sha256'] and sha(src/'analysis.json')==receipt['analysis_sha256']
    analysis=json.loads((src/'analysis.json').read_text())
    if (analysis.get('source_seeds') != [142,143,144,145,146]
            or set(analysis.get('cases',[])) != {'ks','brusselator'}
            or analysis.get('engineering_only') is not False):
        raise ValueError('The complete five-source, two-case production report is required')
    for path,digest in analysis['input_sha256'].items():
        if sha(Path(path)) != digest:
            raise ValueError('Primary report input changed: '+path)
    for path,digest in analysis['supplement']['input_sha256'].items():
        if sha(Path(path)) != digest:
            raise ValueError('Supplementary report input changed: '+path)
    expected={(case,seed) for case in analysis['cases'] for seed in analysis['source_seeds']}
    for section,directory in [(analysis,'development_v1'),(analysis['supplement'],'supplement_v1')]:
        completed=set()
        for path in section['input_sha256']:
            p=Path(path)
            if p.name=='status.json' and p.parent.name==directory:
                status=json.loads(p.read_text())
                if status.get('complete') is not True:
                    raise ValueError('An input cohort is unfinished: '+path)
                completed.add((status['case'],status['source_seed']))
        if completed != expected:
            raise ValueError('All ten completed case/source cohorts are required in '+directory)
    source_text=(src/'manuscript.md').read_text()
    source_text=source_text.replace('Important KS limitation: the observation-only', 'Source-142 validation limitation: the observation-only')
    source_text=source_text.replace('for current diffusion Base (13.11', 'for source-142 diffusion Base (13.11')
    text=source_text.replace('across 1 initialization seeds','for initialization seed 142')
    text=text.replace('## 4. Matched post-training comparisons','## 4. Post-training comparisons under the archived search')
    marker='## 3. Selection, replication and uncertainty\n'
    caveat=('Strategy-level search limitation: each individual arm receives three lambda candidates, but selecting the best of seven coherence singles/pairs/triple uses 21 candidates against three PDE candidates. The archived search matches opportunities per arm, not between best-coherence and PDE strategies. KS B_SF component ablations are excluded from that primary selector. These historical results cannot establish comparability to an equally tuned PDE strategy. New-source studies require a prospectively matched strategy budget and matched Data controls for additional optimization choices.\n\n')
    assert marker in text; text=text.replace(marker,marker+'\n'+caveat)
    marker='## 2. Frozen sources and baseline strength\n'
    caveat=('Training-resolution and gradient contract: KS A/C use a 64-point spatial projection and C uses 17 time slices; Brusselator A/C use 32 by 32 fields. PDE supervision and the native physical endpoints retain 256 spatial resolution. C reports hard topology discrepancies but propagates a straight-through surrogate gradient, not the exact derivative of the hard score. Positive gradient activity does not establish improved physical reconstruction.\n\n')
    assert marker in text; text=text.replace(marker,caveat+marker)
    text=text.replace('This report evaluates','Presentation revision v3 preserves the archived outcomes and figures; it qualifies search budgets, topology/resolution and the source-142 baseline comparison, and repairs pagination.\n\nThis report evaluates',1)
    out.mkdir(parents=True,exist_ok=True)
    images=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',text)
    copies={}
    figure_pdfs=[p.name for p in src.glob('*.pdf') if p.name!='manuscript.pdf']
    for name in ['analysis.json','means.csv','contrasts.csv',*images,*figure_pdfs]:
        shutil.copy2(src/name,out/name); copies[name]=sha(out/name)
    shutil.copytree(src/'provenance',out/'provenance')
    body=ParagraphStyle('body',fontName='Times-Roman',fontSize=10,leading=13.5,spaceAfter=8)
    heading=ParagraphStyle('heading',parent=body,fontName='Times-Bold',fontSize=13,leading=17,spaceBefore=10,keepWithNext=True)
    title=ParagraphStyle('title',parent=heading,fontSize=20,leading=24,alignment=1,spaceAfter=12)
    caption=ParagraphStyle('caption',parent=body,fontSize=8,leading=10.5)
    cell=ParagraphStyle('cell',parent=body,fontSize=8,leading=10,spaceAfter=0)
    story=[]; blocks=re.split(r'\n\s*\n',text.strip())
    for i,b in enumerate(blocks):
        b=b.strip()
        if b.startswith('!['):
            m=re.fullmatch(r'!\[(.*)\]\(([^)]+)\)',b,re.S); assert m,b
            cap,name=m.groups(); w,h=PILImage.open(out/name).size
            width=6.65*inch; height=width*h/w
            group=[Image(str(out/name),width=width,height=height),Paragraph(html.escape(cap),caption)]
            if i>0 and blocks[i-1].strip().startswith('## '): group.insert(0,story.pop())
            story.append(KeepTogether(group))
        elif b.startswith('|'):
            lines=b.splitlines(); rows=[[c.strip() for c in line.strip().strip('|').split('|')] for line in lines if not re.fullmatch(r'[| :\-]+',line)]
            n=len(rows[0]); assert all(len(r)==n for r in rows)
            widths=([.75,1.35,2.2,1.15,1.2] if n==5 else [1.45]+[(6.65-1.45)/(n-1)]*(n-1))
            table=Table([[Paragraph(html.escape(c),cell) for c in r] for r in rows],colWidths=[x*inch for x in widths],repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7f1f2')),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),('LINEBELOW',(0,-1),(-1,-1),.5,colors.grey)])); story.extend([table,Spacer(1,8)])
        elif b.startswith('## '): story.append(Paragraph(html.escape(b[3:]),heading))
        else: story.append(Paragraph(html.escape(b),title if i==0 else body))
    def footer(canvas,doc):
        canvas.setFont('Times-Roman',8); canvas.drawString(.75*inch,.38*inch,'PhyCoFlow | Five-source development report | Presentation revision v3'); canvas.drawRightString(7.5*inch,.38*inch,str(doc.page))
    SimpleDocTemplate(str(out/'manuscript.pdf'),pagesize=(8.27*inch,11.69*inch),leftMargin=.75*inch,rightMargin=.75*inch,topMargin=.65*inch,bottomMargin=.8*inch,title='Canonical sparse reconstruction: five-source development evidence',author='PhyCoFlow').build(story,onFirstPage=footer,onLaterPages=footer)
    (out/'manuscript.md').write_text(text)
    shutil.copyfile(Path(__file__),out/'revise_complete_cohort_v3.py')
    r={'pdf_sha256':sha(out/'manuscript.pdf'),'analysis_sha256':sha(out/'analysis.json'),'source_pdf_sha256':receipt['pdf_sha256'],'source_markdown_sha256':sha(src/'manuscript.md'),'source_report':str(src),'builder_sha256':sha(Path(__file__)),'source_seeds':analysis['source_seeds'],'cases':analysis['cases'],'unchanged_artifacts':copies,'confirmation_claim':False,'outcomes_recomputed':False,'visual_inspection':'pending'}
    (out/'receipt.json').write_text(json.dumps(r,indent=2)+'\n')
    print(out)

if __name__=='__main__': main()
