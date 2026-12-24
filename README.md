# Multinomial Logistic Regression with BFGS

## Project Overview

This project classifies handwritten digits using a reference-class softmax model. A NumPy implementation of BFGS fits the model using analytic gradients and a bisection search along each descent direction. The optimizer exposes the sequence of parameter vectors for inspection.

## Mathematical Background

For $m$ observations, $p$ features and $d$ classes, let $a_i=(1,x_i^\top)^\top$. Set $z_{ij}=a_i^\top\theta_j$ for $j<d$ and $z_{id}=0$. Fixing the last score removes the common shift that leaves softmax probabilities unchanged. The resulting vector has $n=(d-1)(p+1)$ parameters.

$$
P_{ij}=\frac{\exp(z_{ij})}{\sum_{k=1}^d\exp(z_{ik})},\qquad
f(\theta)=-\sum_{i,j}Y_{ij}\log P_{ij}+\frac{\rho}{2}\|\theta\|_2^2.
$$

The derivative of the log-sum-exp term with respect to a score is its class probability. For each estimated class, the gradient is therefore

$$
\nabla_{\theta_j} f=\sum_i (P_{ij}-Y_{ij})a_i+\rho\theta_j.
$$

The penalty includes the intercepts. The code subtracts the maximum score in each row before exponentiation to keep the softmax calculation stable.

## Optimization Method

Starting from zero with $H_0=(d/m)I$, BFGS takes the direction $q=-H_k\nabla f(\theta_k)$. The line search doubles the upper endpoint until the directional derivative becomes nonnegative. Bisection then narrows the bracket to a width of at most 0.01.

For $s=\theta_{k+1}-\theta_k$, $y=\nabla f_{k+1}-\nabla f_k$ and $r=1/(s^\top y)$, the inverse-Hessian update is

$$
H_{k+1}=(I-rsy^\top)H_k(I-rys^\top)+rss^\top.
$$

The implementation expands the products into outer products and skips the update when $s^\top y\leq 0$. It uses $\rho=0.01m$ and stops when $\|\nabla f\|_2\leq 0.1\sqrt{mn}$.

## Implementation

- **grad_llh** returns the unpenalized log-likelihood gradient. **mlogit** reverses its sign and adds the penalty gradient.
- **line_search_BFGS** stores all iterates and a dense inverse-Hessian estimate. The matrix alone needs $O(n^2)$ memory. Neither the outer loop nor the bracketing loop has an iteration cap.
- **mlogit_accuracy** compares the highest score with the one-hot label. **split_mlogit_accuracies** draws 70% of rows without replacement using seed 123456 and evaluates on the training rows and their complement.

## Dataset Description

Use a headered, semicolon-delimited CSV with class labels in the first column and numeric pixel values in the remaining columns. The loader orders classes with NumPy's unique function and uses the last class as the reference. The optional **image_data** helper requires a square number of pixels.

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
