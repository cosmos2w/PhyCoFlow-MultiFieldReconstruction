"""Render the immutable phase-cost snapshot; no runtime or outcome benchmark is implied."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, PageBreak, Image


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--snapshot',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    src,out=args.snapshot,args.output
    if out.exists() and any(out.iterdir()):raise FileExistsError('Preserve rendered reports')
    a=json.loads((src/'analysis.json').read_text());r=json.loads((src/'receipt.json').read_text());assert sha(src/'analysis.json')==r['analysis_sha256']
    for v in a['inputs'].values():assert sha(src/v['copy'])==v['sha256']
    for name,digest in r['artifacts'].items():assert sha(src/name)==digest
    rows=a['completed_phases'];assert len(rows)==r['completed_phase_count']==len({r['path'] for r in rows})
    for row in rows:
        raw=json.loads((src/a['inputs'][row['path']]['copy']).read_text())
        assert raw['steps']==row['executed_updates'] and raw['selected_step']==row['selected_update']
        assert raw['seconds']==row['recorded_phase_seconds']
    for s in a['summary']:
        selected=[r for r in rows if r['case']==s['case'] and r['category']==s['category']]
        assert len(selected)==s['completed_runs'] and sum(r['executed_updates'] for r in selected)==s['executed_updates']
        assert sum(r['recorded_phase_seconds'] for r in selected)==s['recorded_phase_seconds']
    unique={}
    for t in a['teacher_routes']:
        if not t['shared_Base_already_in_source_acquisition']:unique[t['teacher_record']]=t['teacher_recorded_seconds']
    assert sum(unique.values())==a['deduplicated_teacher_seconds']
    out.mkdir(parents=True)
    categories=['source_acquisition','direct_posttraining','ensemble_posttraining','mechanism_ablation','component_ablation','specialist_student']
    cases=['kolmogorov','ks','brusselator','ks_residual'];palette=['#1B6579','#54A3A8','#8DBD91','#C99540','#E3BE77','#99527A']
    fig,ax=plt.subplots(figsize=(8.3,3),constrained_layout=True)
    for i,c in enumerate(cases):
        bottom=0.
        for name,color in zip(categories,palette):
            hours=sum(r['recorded_phase_seconds'] for r in rows if r['case']==c and r['category']==name)/3600
            ax.barh(i,hours,left=bottom,color=color,label=name.replace('_',' ') if i==0 else None)
            bottom+=hours
        ax.text(bottom+.12,i,f'{bottom:.2f} h',va='center',fontsize=9)
    ax.set_yticks(range(4),['Kolmogorov','KS','Brusselator','KS residual']);ax.set_xlabel('Sum of recorded completed-phase seconds / 3600 (not GPU-hours)');ax.invert_yaxis();ax.set_xlim(0,20)
    ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,fontsize=7,loc='lower right',ncol=2)
    fig.savefig(out/'recorded_phase_costs.png',dpi=200,bbox_inches='tight');fig.savefig(out/'recorded_phase_costs.pdf',bbox_inches='tight');plt.close(fig)
    body=ParagraphStyle('body',fontName='Helvetica',fontSize=9.5,leading=13,spaceAfter=8)
    head=ParagraphStyle('head',parent=body,fontName='Helvetica-Bold',fontSize=13,leading=17,spaceBefore=9,keepWithNext=True)
    title=ParagraphStyle('title',parent=head,fontSize=20,leading=24)
    cell=ParagraphStyle('cell',parent=body,fontSize=8,leading=10)
    story=[];md=[]
    def p(t,kind='body'):
        story.append(Paragraph(t,{'body':body,'head':head,'title':title}[kind]));md.append(('## ' if kind=='head' else '# ' if kind=='title' else '')+t+'\n')
    def table(headers,values,widths):
        t=Table([[Paragraph(str(c),cell) for c in row] for row in [headers]+values],colWidths=[x*inch for x in widths],repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E7F1F2')),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),5)]));story.append(t)
        md.append('| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |');md.extend('| '+' | '.join(map(str,row))+' |' for row in values);md.append('')
    total=sum(r['recorded_phase_seconds'] for r in rows)/3600
    noops=[r for r in rows if r['selected_zero']]
    p('Cost provenance for canonical reconstruction studies','title')
    p(f'PhyCoFlow | Completed-phase snapshot, {a["observation_finished_utc"][:10]} UTC | Overall research goal unfinished')
    p(f'This snapshot covers {len(rows)} completed source/post-training phases with {total:.2f} recorded phase-hours. It lists {len(a["pending_declared_phases"])} further declared phases without completion records at observation time. Phase-hours sum overlapping process timers; they are neither allocated GPU-hours nor a controlled training-speed comparison. Evaluation, data generation and several setup costs remain outside these timers.')
    p('1. Completed phase ledger','head')
    story.append(Image(str(out/'recorded_phase_costs.png'),width=6.8*inch,height=2.5*inch));md.append('![Recorded completed-phase costs](recorded_phase_costs.png)\n')
    table(['Case / category','Runs','Updates spent','Selected zero','Phase-hours'],[[s['case']+' / '+s['category'].replace('_',' '),s['completed_runs'],f'{s["executed_updates"]:,}',s['selected_zero_runs'],f'{s["recorded_phase_seconds"]/3600:.3f}'] for s in a['summary']],[2.65,.5,1,.8,1.05])
    p(f'The {len(noops)} zero-update selections still consumed {sum(r["executed_updates"] for r in noops):,} optimizer updates and {sum(r["recorded_phase_seconds"] for r in noops)/3600:.3f} recorded phase-hours. Step-zero output is retained as a no-op outcome, but the search that selected it was not free.')
    p('Scope: the authenticated 622-phase v2 snapshot plus 49 completed KS residual matched-search candidates and three Brusselator sampler-alignment phases. Earlier KS residual Native/Base and shared Brusselator source acquisition are already counted; zero-update imports add no training phase. Other historical datasets and diagnostics are outside this inventory. No missing completion record is interpreted as evidence that a worker stopped.')
    story.append(PageBreak())
    p('2. Specialist acquisition and reuse','head')
    p(f'The recorded OPD cohort has 20 student runs across source seeds 142-144. Their 16 distinct additional teacher runs cost {a["deduplicated_teacher_seconds"]:.1f} recorded seconds. Summing acquisition separately for every student route gives {a["naive_teacher_route_seconds"]:.1f} seconds and double-counts reused teachers. Shared Base acquisition is already in the source category. All teacher acquisition is already included in direct post-training, so neither teacher total should be added to the phase-ledger total.')
    values=[]
    for r in rows:
        if r['category']!='specialist_student' or r['source_seed']!=142:continue
        ts=[t for t in a['teacher_routes'] if t['student_record']==r['path'] and not t['shared_Base_already_in_source_acquisition']]
        values.append([r['profile'].split('/')[-1],f'{r["recorded_phase_seconds"]:.1f}',f'{sum(t["teacher_recorded_seconds"] for t in ts):.1f}',str(sum(t['teacher_executed_updates'] for t in ts)),', '.join(str(t['teacher_selected_update']) for t in ts) or 'shared Base'])
    table(['Source-142 student','Student seconds','Additional teachers, seconds','Teacher updates spent','Teacher selected updates'],values,[1.4,1.05,1.45,1.1,1.0])
    p('Each non-Base teacher in this source-142 table ran 200 updates even though its selected checkpoint is at update 150. The historical OPD table headed "Teacher steps" reports selected checkpoint steps. It must not be read as teacher optimization expenditure. Teacher hashes and recorded acquisition seconds were matched against each saved student identity and current teacher completion record.')
    p('The adaptation uses frozen endpoint-trained teachers and local transition-KL student updates. It changes the optimization path, weight-decay convention and acquisition cost relative to direct endpoint training. Equal student update counts and equal inference calls therefore do not establish equal end-to-end compute. These cost records do not turn the observed negative/mixed OPD reconstruction findings into a speed or accuracy advantage.')
    p('Timing boundaries were inspected in canonical_extension/training.py, canonical_extension/post.py and kolmogorov/scale_opd.py. Timers include in-loop checkpoint validation and checkpoint I/O; they start after initial selection validation/model setup. Direct calibration, final physical evaluation, report rendering, allocation waiting and unsaved interrupted work are excluded. Historical interrupted BC work after its last saved checkpoint may be missing from the accumulated timer.')
    story.append(PageBreak())
    p('3. Inference calls and remaining measurement gaps','head')
    table(['Method / setting','Calls per draw','Calls per evaluated IC'],[['Archived Kolmogorov / 8-step','8','48: three frames, two draws'],['KS residual matched / 8-step','8','16: full trajectory, two draws'],['Brusselator / 8-step','8','48: three frames, two draws'],['Brusselator Align32 / 32-step','32','192: three frames, two draws'],['KS Fourier/cubic interpolation','0 denoiser calls','Interpolation work still has a cost']],[2.8,1.15,2.05])
    p('Calls are specified by the sampler and evaluation contracts, not measured latency. OPD students reuse the eight-step inference sampler without teacher inference. Smoothing retains the underlying denoiser calls and adds Fourier filtering. Residual diffusion also computes its observation-derived interpolant. Grid shape, model size, batch size, memory and preprocessing differ, so call counts cannot substitute for a matched hardware latency benchmark.')
    p('The completed Brusselator trial spent 49,500 training batch forward calls for 1500 updates at 32 steps, 13,500 for 1500 at eight steps, and 49,500 for 5500 at eight steps. These include one native-loss forward per update but exclude selection validation and backward work. The long control selected update 3250 after all 5500 updates and had 23 checkpoint opportunities versus seven for each short arm. All three completed training timers are included in source acquisition above.')
    p('Required additions before complete campaign cost claims: data generation and numerical audits; descriptor calibration and training-only audits; validation-search and final-evaluation wall time; pipeline/report work; interruption losses; peak memory and matched inference latency/throughput. Record these separately rather than manufacturing a total from incomplete timers. A future controlled benchmark should use the same authorized hardware, warmed-up models, fixed sensor inputs, batch/draw counts and synchronization around the measured region.')
    p('4. Verification and reproducibility','head')
    p(f'The extension authenticates the immutable v2 snapshot and its inputs, then checks all 52 added completion records, budgets and checkpoint digests against the completed study reports. Earlier checkpoints are retained as the v2 observation, not rehashed by this extension. Historical Kolmogorov completion records generally lack stored best-checkpoint digests; their snapshot hashes do not independently prove historical immutability. The renderer rechecks archived-input checksums and reconciles all {len(rows)} phase rows, group sums and teacher deduplication against raw snapshots.')
    p('Extension observation interval: '+a['observation_started_utc']+' through '+a['observation_finished_utc']+'. Earlier records retain their v2 observation provenance. The separate allocation-v3 inventory records 27.285278 allocated H100-hours across four named completed jobs; it overlaps this phase ledger and must not be added. Neither inventory measures active GPU time, monetary charges or all historical campaign costs.')
    p(f'Reproduce with the repository virtual environment: python docs/cross-canonical-cost-results/render_v3.py --snapshot {src} --output /tmp/phycoflow-cost-report-v3. Use a fresh output directory. Complete coverage of this declared ledger does not establish completion of the overall research goal.')
    def footer(c,d):c.setFont('Helvetica',8);c.drawString(.7*inch,.4*inch,'PhyCoFlow | Recorded phase costs, not total GPU usage');c.drawRightString(7.5*inch,.4*inch,str(d.page))
    SimpleDocTemplate(str(out/'manuscript.pdf'),pagesize=(8.27*inch,11.69*inch),leftMargin=.7*inch,rightMargin=.7*inch,topMargin=.6*inch,bottomMargin=.7*inch,title='Cost provenance for canonical reconstruction studies',author='PhyCoFlow').build(story,onFirstPage=footer,onLaterPages=footer)
    (out/'manuscript.md').write_text('\n'.join(md)+'\n')
    (out/'receipt.json').write_text(json.dumps({'snapshot_analysis_sha256':sha(src/'analysis.json'),'renderer_sha256':sha(Path(__file__)),'artifacts':{p.name:sha(p) for p in out.iterdir() if p.is_file()},'visual_inspection':'pending','campaign_complete':False,'confirmation_claim':False},indent=2)+'\n')
    print(json.dumps({'rendered':str(out),'phase_count':len(rows),'recorded_phase_hours':total,'noops':len(noops)}))


if __name__=='__main__':main()
