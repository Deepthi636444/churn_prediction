from django.shortcuts import render, redirect
from .forms import PredictionForm
from .models import Prediction
from django.http import JsonResponse
import os
import sys
import importlib
from django.conf import settings

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def index(request):
	"""Landing page with project summary and links."""
	return render(request, 'predictor/index.html')


def predict_view(request):
	result = None
	if request.method == 'POST':
		form = PredictionForm(request.POST)
		if form.is_valid():
			data = form.to_dict()
			# Lazy import to avoid heavy deps at module import
			try:
				from .ml.predictor import load_model, predict_from_dict
			except Exception as e:
				# Provide a friendly error page explaining how to install deps
				msg = (
					"Machine learning dependencies are missing in the Python environment running this server. "
					"Activate your project virtual environment and install requirements.txt, then restart the server. "
					f"Error: {e}"
				)
				return render(request, 'predictor/error.html', {'message': msg})

			try:
				model_bundle = load_model()
				# ensure input values match model feature names and types
				feature_names = model_bundle.get('feature_names', [])
				input_vector = [float(data.get(f, 0.0)) for f in feature_names]

				# call predictor helper which now returns textual reasons too
				prob, label, reasons, reasons_text = predict_from_dict(model_bundle, data)

				# classify risk category by probability thresholds (percent)
				p_pct = prob * 100.0
				if p_pct > 70.0:
					risk = 'High'
				elif p_pct >= 10.0:
					risk = 'Medium'
				else:
					risk = 'Low'
			except Exception as e:
				msg = f"Error loading model or making prediction: {e}"
				return render(request, 'predictor/error.html', {'message': msg})

			# Save to DB
			pred = Prediction.objects.create(
				input_data=data, probability=prob, predicted_label=label, reasons=reasons
			)

			result = {
				'probability': prob,
				'stay': 1.0 - prob,
				'label': label,
				'risk': risk,
				'reasons': reasons,
				'feature_names': feature_names,
				'input_vector': input_vector,
				'reasons_text': reasons_text,
			}
	else:
		form = PredictionForm()

	return render(request, 'predictor/predict.html', {'form': form, 'result': result, 'debug': settings.DEBUG})


def dashboard(request):
	"""Render dashboard page; charts fetch data from api_stats endpoint."""
	return render(request, 'predictor/dashboard.html')


def api_stats(request):
	"""Return JSON stats for charts (based on Prediction records)."""
	qs = Prediction.objects.all()
	total = qs.count()
	churned = qs.filter(predicted_label=True).count()
	stay = total - churned

	# risk aggregation from stored probabilities
	risk_counts = {'High': 0, 'Medium': 0, 'Low': 0}
	for p in qs.values_list('probability', flat=True):
		try:
			p_pct = float(p) * 100.0
		except Exception:
			p_pct = 0.0
		if p_pct > 70.0:
			risk_counts['High'] += 1
		elif p_pct >= 10.0:
			risk_counts['Medium'] += 1
		else:
			risk_counts['Low'] += 1

	# Feature importance: try load model info if available
	try:
		from .ml.predictor import load_model

		bundle = load_model()
		feature_importances = bundle.get('feature_importances', {})
	except Exception:
		feature_importances = {}

	return JsonResponse({
		'total': total,
		'churned': churned,
		'stay': stay,
		'feature_importances': feature_importances,
		'risk_counts': risk_counts,
	})


def health(request):
	"""Return basic diagnostic info about the running Python and ML deps."""
	info = {
		'python_executable': sys.executable,
		'python_version': sys.version,
	}

	# check for key ML packages
	for pkg in ('joblib', 'sklearn', 'pandas', 'numpy'):
		spec = importlib.util.find_spec(pkg)
		info[f'{pkg}_installed'] = spec is not None

	# model bundle existence and feature names if available
	try:
		from .ml.predictor import MODEL_PATH, load_model

		info['model_bundle_exists'] = MODEL_PATH.exists()
		if MODEL_PATH.exists():
			bundle = load_model()
			info['model_feature_names'] = bundle.get('feature_names', [])
			info['model_has_importances'] = 'feature_importances' in bundle
		else:
			info['model_feature_names'] = []
			info['model_has_importances'] = False
	except Exception:
		info['model_bundle_exists'] = False
		info['model_feature_names'] = []
		info['model_has_importances'] = False

	return JsonResponse(info)


def debug_predict(request):
	"""Return a prediction for query params. Enabled only when DEBUG=True.

	Example: /debug_predict/?tenure=12&monthly_charges=70&total_charges=840&num_services=3&age=40
	"""
	if not settings.DEBUG:
		return JsonResponse({'error': 'debug_predict is only available when DEBUG=True'}, status=403)

	# build input dict from query params
	params = {k: request.GET.get(k) for k in request.GET.keys()}
	# try convert to floats where possible
	X = {}
	for k, v in params.items():
		try:
			X[k] = float(v)
		except Exception:
			X[k] = v

	try:
		from .ml.predictor import load_model, predict_from_dict
		bundle = load_model()
		res = predict_from_dict(bundle, X)
		# support both 3-tuple (old) and 4-tuple (with textual reasons)
		if isinstance(res, tuple) and len(res) == 3:
			proba, label, reasons = res
			reasons_text = []
		else:
			proba, label, reasons, reasons_text = res

		# compute risk category
		p_pct = proba * 100.0
		if p_pct > 70.0:
			risk = 'High'
		elif p_pct >= 10.0:
			risk = 'Medium'
		else:
			risk = 'Low'

		return JsonResponse({'probability': proba, 'label': bool(label), 'reasons': reasons, 'reasons_text': reasons_text, 'risk': risk})
	except Exception as e:
		return JsonResponse({'error': str(e)}, status=500)

