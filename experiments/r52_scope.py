"""Budget amendment after the external block was withdrawn; do not change any prior selection.
Use before score generation or decisions. Preserve all earlier preregistrations.
"""
import r52_policy as Z
from r52_policy import J,D,S,R,Path,os,sys
SCRIPT=Path(__file__).resolve()
RECORD=S/'budget-revision.json'
COMPARE=(55,63)
def doc():
    user=J/'logs/52p1Remaining.withdrawn'
    assert user.stat().st_size>0 and (J/'logs/52p1Remaining.log').stat().st_size==0
    assert R.read(S/'readout.json')['immutable']==Z.LOCK
    assert R.read(J/'results/49A/decision.json')['strong']=='D3'
    return dict(prior=Z.ensure(),selection=Z.LOCK,script=R.sha(SCRIPT),withdrawal=R.sha(user),created_utc='2026-12-26 after 09:35 budget revision, before reading any R52 quality',
       objective='Prioritize K5 and independent validation. No additional MAtCha or DP-GS training. Leave all original preregistrations and original sealed rows intact.',
       counts=dict(DTU_K5=15,K5Center=15,K5_six_repeats=[1,2,3],new_DPGS=list(COMPARE),new_MAtCha=list(COMPARE),new_MAtChaDA3=list(COMPARE),external=6),
       rationale='Only the first two preordered controls were initiated at the change of budget. Not selected based on quality. First run only; external baseline and repeat timing slots are unavailable. No completion work.',
       main='Report 15 native K5, all 15 centered paired sensitivity, 6x3 K5 timing and quality spread, and new ETH3D six with K5 D7, D3 and D0. Identical gates, no model promotion or adaptation.',
       primary_complete='Insufficient controls for n=15 primary equivalence or noninferiority. State not established regardless of point estimates. The 2 new fields are checks only. Keep both aperture and mask companions where available.',
       old_dp='Secondary: if verified, reuse only already completed R46Q native1 six outputs and report 6/6 with the matching K5 subset, distinct from two current controls. No substitution or splicing. Fixed author pretrained inputs. Disclose historical timing separately.',
       old_matcha='Only document prior results when provenance, same scenes, and camera protocols can be established. Never fill missing cells or time with historical scores.',
       scope='Omit supplementary M0 on external ETH. Keep all 245 held views including black images. Match the original near split. No changes to thresholds or seeds. Computation saved goes to K5 verification and mechanism analysis outside selection.')
def verify():
    assert R.read(RECORD)==doc()
    return R.sha(RECORD)
if __name__=='__main__':
    if not RECORD.is_file():R.put(RECORD,doc())
    print('SCOPE52',verify(),Z.ensure(),flush=True)
