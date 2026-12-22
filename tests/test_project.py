import pytest
from rocky_advanced.core.project import create_project_manifest,save_project_manifest,load_project_manifest

def test_project_manifest_roundtrip(tmp_path):
    p=tmp_path/"project.json"
    manifest=create_project_manifest("Test","DEM")
    save_project_manifest(p,manifest)
    assert load_project_manifest(p)["project_name"]=="Test"

def test_project_rejects_wrong_application(tmp_path):
    p=tmp_path/"bad.json";p.write_text('{"application":"other","schema_version":1}')
    with pytest.raises(ValueError): load_project_manifest(p)
