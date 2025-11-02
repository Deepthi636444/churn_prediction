from django import forms


class PredictionForm(forms.Form):
    # Example input fields; adapt to your dataset
    tenure = forms.FloatField(
        label='Tenure (months)', min_value=0,
        widget=forms.NumberInput(attrs={'class': 'form-control', 'placeholder': 'e.g. 12'})
    )
    monthly_charges = forms.FloatField(
        label='Monthly Charges', min_value=0,
        widget=forms.NumberInput(attrs={'class': 'form-control', 'placeholder': 'e.g. 49.99'})
    )
    total_charges = forms.FloatField(
        label='Total Charges', min_value=0,
        widget=forms.NumberInput(attrs={'class': 'form-control', 'placeholder': 'e.g. 599.88'})
    )
    num_services = forms.IntegerField(
        label='Number of Services', min_value=0,
        widget=forms.NumberInput(attrs={'class': 'form-control', 'placeholder': 'e.g. 3'})
    )
    # New fields requested by user
    frequency = forms.FloatField(
        label='Usage Frequency (sessions per week)', min_value=0,
        widget=forms.NumberInput(attrs={'class': 'form-control', 'placeholder': 'e.g. 8'})
    )
    num_connections = forms.IntegerField(
        label='Number of Connections / Devices', min_value=0,
        widget=forms.NumberInput(attrs={'class': 'form-control', 'placeholder': 'e.g. 2'})
    )
    duration_of_usage = forms.FloatField(
        label='Average Session Duration (minutes)', min_value=0,
        widget=forms.NumberInput(attrs={'class': 'form-control', 'placeholder': 'e.g. 25'})
    )
    age = forms.IntegerField(
        label='Customer Age', min_value=0,
        widget=forms.NumberInput(attrs={'class': 'form-control', 'placeholder': 'e.g. 34'})
    )

    def to_dict(self):
        """Return cleaned data as a flat dict suitable for the ML predictor."""
        return {k: float(v) for k, v in self.cleaned_data.items()}
