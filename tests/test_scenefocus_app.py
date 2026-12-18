"""Application tests. Synthetic fixtures never count as trained-model evidence."""
import io
import numpy as np
import pytest
from PIL import Image
from src.scenefocus.inference import (CLASSES, InferenceService, decode_image,
    flag_result, perturb, validate_probabilities, annotate)

class Classifier:
    class_names = CLASSES
    def predict(self, image):
        return dict(zip(CLASSES, [.1,.5,.1,.1,.1,.1]))

class Agent:
    def act(self, obs, deterministic=False):
        assert obs.dtype == np.uint8 and deterministic
        return 5

def test_decode_and_perturbations():
    img = Image.new("RGB",(40,30),"green")
    raw = io.BytesIO()
    img.save(raw,format="PNG")
    assert decode_image(raw.getvalue()).size == (40,30)
    for name in ("Flou","Bruit","Luminosité réduite","Occultation"):
        assert perturb(img,name,3).size == img.size
    with pytest.raises(ValueError):
        decode_image(b"")

def test_cnn_only_and_flags():
    result = InferenceService(Classifier()).analyze(Image.new("RGB",(32,32)))
    assert result["focused"] is None
    assert result["baseline"]["label"] == "forest"
    assert len(flag_result(result,.6,"street")) == 2

def test_invalid_probabilities():
    with pytest.raises(ValueError):
        validate_probabilities({c:1 for c in CLASSES})

def test_real_environment_interface_with_fixture():
    mod = pytest.importorskip("src.environment.region_selection")
    img = Image.new("RGB",(50,40),"blue")
    result = InferenceService(Classifier(),Agent(),mod.RegionSelectionEnv).analyze(img)
    assert result["steps"] == 1
    assert result["stop_reason"] == "agent_stop"
    assert result["focused"]["label"] == "forest"
    assert len(result["trajectory"]) == 2
    assert annotate(img,result["final_window"]).size == img.size

def test_checkpoint_loading_and_real_policy(tmp_path):
    classifier = pytest.importorskip("src.models.classifier")
    reinforce = pytest.importorskip("src.agents.reinforce")
    pytest.importorskip("src.environment.region_selection")
    import torch
    cnn, policy = tmp_path/"cnn.pt", tmp_path/"policy.pt"
    model = classifier.build_resnet18(6,pretrained=False)
    torch.save({"class_names":list(CLASSES),"model_state_dict":model.state_dict()},cnn)
    reinforce.ReinforceAgent().save(policy)
    result = InferenceService.from_paths(cnn,policy).analyze(Image.new("RGB",(48,48)),max_steps=2)
    assert result["focused"] is not None
    assert 1 <= result["steps"] <= 2
    assert len(result["provenance"]["cnn_sha256"]) == 64

def test_streamlit_without_models(monkeypatch,tmp_path):
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    monkeypatch.setenv("SCENEFOCUS_CNN",str(tmp_path/"missing.pt"))
    monkeypatch.setenv("SCENEFOCUS_POLICY",str(tmp_path/"missing-policy.pt"))
    app = Path(__file__).resolve().parents[1]/"app/streamlit_app.py"
    ui = AppTest.from_file(str(app),default_timeout=30).run()
    assert not ui.exception
    for page in ("Analyse d'images","Robustesse","Laboratoire","Historique","Configuration"):
        ui.sidebar.radio[0].set_value(page).run()
        assert not ui.exception, page
