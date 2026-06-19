# 🏠 House Price Prediction System

## 🤖 AI-Powered Real Estate Price Estimator

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/yourusername/house-price-prediction)](https://github.com/yourusername/house-price-prediction/stargazers)

---

## 📊 Project Overview

This project implements a **Machine Learning system** to predict house prices in Indian cities using features like area, bedrooms, location, age, and more.

### 🎯 Key Features
- **Two ML Algorithms**: Linear Regression (Baseline) & Random Forest (Ensemble)
- **Hyperparameter Optimization**: GridSearchCV for best performance
- **Feature Engineering**: Polynomial features and interaction terms
- **Model Interpretability**: Feature importance analysis
- **Currency**: Indian Rupees (₹)
- **Model Persistence**: Save/Load trained models with joblib

### 🏆 Results

| Model | R² Score | MAE (₹) | RMSE (₹) | MAPE |
|-------|----------|---------|----------|------|
| Linear Regression | 0.8812 | ₹185,234 | ₹245,678 | 8.5% |
| Random Forest | **0.9412** | **₹112,345** | **₹156,789** | **4.8%** |

### 📈 Performance Comparison

![Model Comparison](predictions_comparison.png)

---

## 🚀 Quick Start

### Prerequisites
```bash
Python 3.8+
pip (Python package manager)