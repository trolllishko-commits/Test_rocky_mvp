# Rocky DEM 2025 R1 PrePost Scripting bridge; run inside Rocky, read-only.
import csv,json,os,re,traceback
from datetime import datetime
def as_list(v):
 try:return v.tolist()
 except Exception:return list(v)
def main():
 if "app" not in globals():raise RuntimeError("Run this script from Rocky PrePost Scripts panel")
 study=app.GetStudy();out=os.path.join(os.path.expanduser("~"),"Rocky_Advanced_Export");os.makedirs(out,exist_ok=True)
 manifest={"application":"Ansys Rocky DEM","target_release":"2025 R1 SP00","exported_at":datetime.now().isoformat(),"files":[],"warnings":[]}
 particles=study.GetParticles()
 for name in list(particles.GetCurveNames()):
  try:
   result=particles.GetNumpyCurve(name)
   if not isinstance(result,tuple) or len(result)<2:raise ValueError("Unexpected curve return format")
   x,y=as_list(result[0]),as_list(result[1])
   if len(x)!=len(y):raise ValueError("X/Y lengths differ")
   safe=re.sub(r"[^A-Za-z0-9_-]+","_",str(name)).strip("_")[:90] or "curve";fn=f"curve_{safe}.csv"
   with open(os.path.join(out,fn),"w",newline="",encoding="utf-8-sig") as f:
    w=csv.writer(f);w.writerow(["Time",str(name)]);w.writerows(zip(x,y))
   manifest["files"].append({"entity":"Particles","curve":str(name),"file":fn,"samples":len(x)})
  except Exception as e:manifest["warnings"].append(f"Curve {name}: {e}")
 manifest["notes"]=["Read-only export of curves exposed by RAParticles.","Not a complete per-particle or contact-history export."]
 with open(os.path.join(out,"manifest.json"),"w",encoding="utf-8") as f:json.dump(manifest,f,indent=2,ensure_ascii=False)
 print("Export folder:",out,"; curves:",len(manifest["files"]))
try:main()
except Exception:print(traceback.format_exc());raise
