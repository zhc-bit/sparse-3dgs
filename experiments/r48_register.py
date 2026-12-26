"""Prospective dataset registration before any new model. No media or GT read."""
from pathlib import Path
import json,hashlib,sys
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def registration():
    return dict(issued_utc="2026-12-26 05:23",source="ETH3D training high resolution DSLR, independent laser depth in metres",
        scenes=["electro","facade","playground","relief","relief_2","terrains"],
        outdoor=["electro","facade","playground"],indoor=["relief","relief_2","terrains"],reserve=[],
        seen=dict(DTU=[24,37,40,106,55,63,65,69,83,97,105,110,114,118,122],
            ETH3D=["courtyard","delivery_area","kicker","meadow","office","pipes","terrace"]),
        extra_exposure="candidate names, existence, cameras, byte size and archive checksums only. No access to test scores, GT or target imagery.",
        exposure_search="Prior experiment index, historical ETH3D receipts and R42plus report text, json and tables. Foundation training overlap unknown.",
        caveat="Six named capture sequences only. Conservative site sensitivity excludes relief_2 (hall as relief), terrains (basement as pipes).",
        sites=["electro","facade","playground","relief"], license="ETH3D CC BY-NC-SA 4.0, https://www.eth3d.net/",
        sort="lexicographic; keep missing counts, no substitutions or scene specific retuning",
        poses="r46_ethpercam.ranking from f6a52eaef with per-image calibration; .383673/median triplet baseline",
        near="held iff mean top two frustum overlaps >= .5",all_held="all others including zero coverage",
        strong="non-K5 D2-D5 best dev-four mean CD, lexicographic tie; report original K5 independently",
        scoring="after all predictions sealed, equal cameras within scene then equal scenes, 2/5/10 cm, cap 20 cm, paired bootstrap 520023",
        submissions="one blinded locked opening only; if Kstar=K5 deduplicate")
if __name__=="__main__":print(json.dumps(registration(),sort_keys=True,indent=2))
