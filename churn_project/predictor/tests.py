from django.test import TestCase, Client
from django.urls import reverse
from .models import Prediction
from .ml.predictor import load_model, predict_from_dict
import os


class PredictorTests(TestCase):
    def setUp(self):
        # create a demo prediction entry
        self.client = Client()
        self.sample_input = {
            'tenure': 12,
            'monthly_charges': 70,
            'total_charges': 840,
            'num_services': 3,
            'age': 40,
            # new fields
            'frequency': 8,
            'num_connections': 2,
            'duration_of_usage': 25,
        }

    def test_index_renders(self):
        resp = self.client.get(reverse('predictor:index'))
        self.assertEqual(resp.status_code, 200)

    def test_predict_page_loads(self):
        resp = self.client.get(reverse('predictor:predict'))
        self.assertEqual(resp.status_code, 200)

    def test_model_bundle_loads(self):
        # Should load the demo bundle created earlier by CI or by local developer
        bundle = load_model()
        self.assertIn('model', bundle)
        self.assertIn('feature_names', bundle)

    def test_predict_from_dict(self):
        bundle = load_model()
        res = predict_from_dict(bundle, self.sample_input)
        # support both old (3-tuple) and new (4-tuple with textual reasons)
        if isinstance(res, tuple) and len(res) == 3:
            proba, label, reasons = res
            reasons_text = []
        else:
            proba, label, reasons, reasons_text = res

        self.assertIsInstance(proba, float)
        self.assertIsInstance(label, (bool, int))
        self.assertIsInstance(reasons, list)
        self.assertIsInstance(reasons_text, list)

    def test_post_predict_creates_db_entry(self):
        # Post to predict view and ensure a Prediction record is created
        resp = self.client.post(reverse('predictor:predict'), data=self.sample_input)
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(Prediction.objects.exists())
        # Ensure the rendered context includes the risk category
        # response.context is available because the view renders a template
        ctx = resp.context
        if ctx and 'result' in ctx:
            self.assertIn('risk', ctx['result'])
from django.test import TestCase
# Create your tests here.
