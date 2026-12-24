# Multinomial Logistic Regression with BFGS

## Project Overview

This project classifies handwritten digits using a reference-class softmax model. A NumPy implementation of BFGS fits the model using analytic gradients and a bisection search along each descent direction. The optimizer exposes the sequence of parameter vectors for inspection.

## Mathematical Background

The model uses the last digit class as a reference. Its score is fixed at zero because adding the same constant to every score leaves the probabilities unchanged. With *p* features and *d* classes, the model estimates **n = (d − 1)(p + 1)** coefficients, including one intercept per fitted class.

For observation *i*, the vector *aᵢ* contains a leading 1 followed by the pixel values. Each fitted class *j* has a coefficient vector θ<sub>j</sub>. Softmax converts the scores into probabilities by summing over all classes *k*, including the reference class.

> **Class score** &nbsp; z<sub>ij</sub> = aᵢᵀ θ<sub>j</sub>
>
> `Probability` &nbsp; P<sub>ij</sub> = exp(z<sub>ij</sub>) / Σ<sub>k</sub> exp(z<sub>ik</sub>)

The objective combines the negative log-likelihood of the one-hot labels *Y* with a quadratic penalty on all fitted coefficients, including intercepts. Differentiating the log of the softmax denominator gives the class probability. Subtracting the observed label gives the residual used in the gradient.

> `Objective` &nbsp; f(θ) = −Σ<sub>i,j</sub> Y<sub>ij</sub> log P<sub>ij</sub> + (ρ / 2) ‖θ‖₂²
>
> **Gradient for class j** &nbsp; ∇<sub>j</sub> f = Σᵢ (P<sub>ij</sub> − Y<sub>ij</sub>) aᵢ + ρ θ<sub>j</sub>

The code subtracts the maximum score in each row before exponentiation to keep the softmax calculation stable.

## Optimization Method

For *m* training rows, the algorithm starts with zero coefficients, an inverse-Hessian estimate H = (d / m) I and a penalty weight ρ = 0.01m.

1. **Choose a direction.** Multiply the negative objective gradient by the current inverse-Hessian estimate, giving q = −H ∇f(θ).
2. **Find a step length.** Double the upper endpoint until the directional derivative becomes nonnegative. Use bisection to narrow the interval to a width of at most 0.01 and take its midpoint.
3. **Update the curvature estimate.** Let *s* be the parameter step and *y* the change in gradient. When sᵀy is positive, set r = 1 / (sᵀy) and apply the BFGS update below. Otherwise, keep the current estimate.

> **Inverse-Hessian update** &nbsp; H<sub>next</sub> = (I − rsyᵀ) H (I − rysᵀ) + rssᵀ

The implementation expands the matrix products into outer products. Training stops when the gradient norm satisfies ‖∇f‖₂ ≤ 0.1 √(mn).

## Implementation

- `grad_llh` returns the unpenalized log-likelihood gradient. `mlogit` reverses its sign and adds the penalty gradient.
- `line_search_BFGS` stores all iterates and a dense inverse-Hessian estimate. The matrix alone needs O(n²) memory. Neither the outer loop nor the bracketing loop has an iteration cap.
- `mlogit_accuracy` compares the highest score with the one-hot label. `split_mlogit_accuracies` draws 70% of rows without replacement using seed 123456 and evaluates on the training rows and their complement.

## Dataset Description

Use a headered, semicolon-delimited CSV with class labels in the first column and numeric pixel values in the remaining columns. The loader orders classes with NumPy's unique function and uses the last class as the reference. The optional `image_data` helper requires a square number of pixels.

The loader rescales all pixels using a single global minimum and maximum before splitting. Constant inputs map to zero. This means test pixels can affect the scale used during training. For strict holdout evaluation, estimate the bounds from the training rows alone. The dataset is excluded from the repository.

## Installation and Usage

From the repository root, set up a Python environment.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

Place your CSV at `data/digits.csv` and run the following example. The module defines functions and produces no output when executed alone.

~~~bash
python - <<'PY'
from main import load_data, split_mlogit_accuracies

X, Y = load_data("data/digits.csv")
train, test = split_mlogit_accuracies(X, Y)
print("Training accuracy:", train)
print("Test accuracy:", test)
PY
~~~

## Academic Context

Developed for Nonlinear Optimization in the BSc Econometrics & Operations Research programme at Erasmus University Rotterdam. The project applies likelihood-based estimation, directional derivatives and quasi-Newton updates to multiclass classification.
