# Rocky DEM 2025 R1 SP00 PrePost bridge. Read-only; run inside Rocky.
import csv, json, os, re, traceback
from datetime import datetime

def _list(value):
    try:
        return value.tolist()
    except Exception:
        return list(value)

def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")[:90] or "curve"

def _export_curves(entity, entity_name, out_dir, manifest):
    try:
        names=list(entity.GetCurveNames())
    except Exception as exc:
        manifest["warnings"].append("%s.GetCurveNames: %s" % (entity_name, exc))
        return
    for name in names:
        try:
            result=entity.GetNumpyCurve(name)
            if not isinstance(result, tuple) or len(result)<2:
                raise ValueError("GetNumpyCurve did not return (time, values)")
            x,y=_list(result[0]),_list(result[1])
            if len(x)!=len(y):
                raise ValueError("X/Y lengths differ")
            filename="%s_curve_%s.csv" % (_safe_name(entity_name),_safe_name(name))
            with open(os.path.join(out_dir,filename),"w",newline="",encoding="utf-8-sig") as stream:
                writer=csv.writer(stream)
                writer.writerow(["Time",str(name)])
                writer.writerows(zip(x,y))
            manifest["files"].append({"entity":entity_name,"kind":"curve","name":str(name),
                                      "file":filename,"samples":len(x),"status":"available"})
        except Exception as exc:
            manifest["warnings"].append("%s / %s: %s" % (entity_name,name,exc))

def _grid_function_inventory(entity, entity_name, manifest):
    try:
        names=list(entity.GetGridFunctionNames())
        manifest["grid_functions"][entity_name]=[str(n) for n in names]
    except Exception as exc:
        manifest["warnings"].append("%s.GetGridFunctionNames: %s" % (entity_name,exc))

def main():
    if "app" not in globals():
        raise RuntimeError("Run this script from the Rocky PrePost Scripts panel")
    study=app.GetStudy()
    out_dir=os.path.join(os.path.expanduser("~"),"Rocky_Advanced_Export")
    os.makedirs(out_dir,exist_ok=True)
    manifest={"application":"Ansys Rocky DEM","target_release":"2025 R1 SP00",
              "exported_at":datetime.now().isoformat(),"mode":"read_only",
              "files":[],"warnings":[],"grid_functions":{},"capabilities":{}}
    particles=study.GetParticles()
    manifest["capabilities"]["particles"]=True
    _export_curves(particles,"Particles",out_dir,manifest)
    _grid_function_inventory(particles,"Particles",manifest)
    try:
        contact_data=study.GetContactData()
        manifest["capabilities"]["contact_data_object"]=contact_data is not None
        try:
            manifest["capabilities"]["contact_collection_enabled"]=bool(contact_data.GetCollectContactsData())
        except Exception:
            try:
                manifest["capabilities"]["contact_collection_enabled"]=bool(contact_data.IsCollectContactsDataEnabled())
            except Exception:
                manifest["capabilities"]["contact_collection_enabled"]=None
        _export_curves(contact_data,"ContactData",out_dir,manifest)
        _grid_function_inventory(contact_data,"ContactData",manifest)
    except Exception as exc:
        manifest["capabilities"]["contact_data_object"]=False
        manifest["warnings"].append("Contact data unavailable: %s" % exc)
    manifest["notes"]=[
        "Only curves returned by documented GetCurveNames/GetNumpyCurve are exported.",
        "Grid-function names are inventoried; arrays are not exported by this bridge version.",
        "Particle-by-particle trajectories and contact-pair histories are not claimed.",
        "Availability depends on saved results and enabled data collection in the source Rocky study."
    ]
    with open(os.path.join(out_dir,"manifest.json"),"w",encoding="utf-8") as stream:
        json.dump(manifest,stream,indent=2,ensure_ascii=False)
    print("Rocky Advanced export:",out_dir,"files:",len(manifest["files"]),
          "warnings:",len(manifest["warnings"]))

try:
    main()
except Exception:
    print(traceback.format_exc())
    raise
