from django import forms
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.contrib.auth.models import User
from .models import UploadedDataset


class LoginForm(AuthenticationForm):
    username = forms.CharField(
        widget=forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'Username'})
    )
    password = forms.CharField(
        widget=forms.PasswordInput(attrs={'class': 'form-control', 'placeholder': 'Password'})
    )


class RegisterForm(UserCreationForm):
    email = forms.EmailField(
        widget=forms.EmailInput(attrs={'class': 'form-control', 'placeholder': 'Email'})
    )

    class Meta:
        model = User
        fields = ['username', 'email', 'password1', 'password2']

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for field in self.fields.values():
            field.widget.attrs['class'] = 'form-control'


class DatasetUploadForm(forms.ModelForm):
    class Meta:
        model = UploadedDataset
        fields = ['uploaded_file']
        widgets = {
            'uploaded_file': forms.FileInput(attrs={'class': 'form-control', 'accept': '.csv'})
        }


LANGUAGE_CHOICES = [
    ('Java', 'Java'), ('C++', 'C++'), ('Python', 'Python'),
    ('JavaScript', 'JavaScript'), ('C#', 'C#'),
]
MODULE_CHOICES = [
    ('UI', 'UI'), ('Backend', 'Backend'), ('API', 'API'),
    ('Security', 'Security'), ('Database', 'Database'), ('Analytics', 'Analytics'),
]


class PredictionForm(forms.Form):
    module_name = forms.CharField(
        max_length=200, required=False,
        widget=forms.TextInput(attrs={'class': 'form-control', 'placeholder': 'e.g. LoginModule'})
    )
    programming_language = forms.ChoiceField(
        choices=LANGUAGE_CHOICES,
        widget=forms.Select(attrs={'class': 'form-select'})
    )
    module_type = forms.ChoiceField(
        choices=MODULE_CHOICES,
        widget=forms.Select(attrs={'class': 'form-select'})
    )
    lines_of_code = forms.IntegerField(
        min_value=1, max_value=100000, initial=500,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    cyclomatic_complexity = forms.IntegerField(
        min_value=1, max_value=200, initial=10,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    code_churn = forms.IntegerField(
        min_value=0, max_value=5000, initial=100,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    number_of_functions = forms.IntegerField(
        min_value=1, max_value=500, initial=20,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    inheritance_depth = forms.IntegerField(
        min_value=0, max_value=20, initial=2,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    coupling = forms.IntegerField(
        min_value=0, max_value=50, initial=5,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    cohesion = forms.FloatField(
        min_value=0.0, max_value=1.0, initial=0.6,
        widget=forms.NumberInput(attrs={'class': 'form-control', 'step': '0.01'})
    )
    comment_density = forms.FloatField(
        min_value=0.0, max_value=1.0, initial=0.2,
        widget=forms.NumberInput(attrs={'class': 'form-control', 'step': '0.01'})
    )
    developer_experience = forms.IntegerField(
        min_value=0, max_value=30, initial=3,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    prior_bugs = forms.IntegerField(
        min_value=0, max_value=200, initial=5,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    test_coverage = forms.FloatField(
        min_value=0.0, max_value=100.0, initial=70.0,
        widget=forms.NumberInput(attrs={'class': 'form-control', 'step': '0.1'})
    )
    code_review_time = forms.FloatField(
        min_value=0.0, max_value=100.0, initial=5.0,
        widget=forms.NumberInput(attrs={'class': 'form-control', 'step': '0.1'})
    )
    response_time = forms.FloatField(
        min_value=0.0, max_value=100.0, initial=2.0,
        widget=forms.NumberInput(attrs={'class': 'form-control', 'step': '0.01'})
    )
    memory_usage = forms.FloatField(
        min_value=0.0, max_value=10000.0, initial=500.0,
        widget=forms.NumberInput(attrs={'class': 'form-control', 'step': '0.1'})
    )
