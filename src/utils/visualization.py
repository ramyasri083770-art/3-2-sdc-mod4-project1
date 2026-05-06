import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def plot_training_history(history, title="Model Training History"):
    """Plot training history"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot loss
    ax1.plot(history.history['loss'], label='Training Loss')
    if 'val_loss' in history.history:
        ax1.plot(history.history['val_loss'], label='Validation Loss')
    ax1.set_title(f'{title} - Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Plot metrics
    metric_name = 'mae' if 'mae' in history.history else list(history.history.keys())[1]
    ax2.plot(history.history[metric_name], label=f'Training {metric_name.upper()}')
    if f'val_{metric_name}' in history.history:
        ax2.plot(history.history[f'val_{metric_name}'], label=f'Validation {metric_name.upper()}')
    ax2.set_title(f'{title} - {metric_name.upper()}')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel(metric_name.upper())
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()

def plot_water_quality_timeseries(data, params=['ph', 'temperature', 'turbidity', 'dissolved_oxygen']):
    """Plot water quality parameters over time"""
    
    fig = make_subplots(
        rows=len(params), cols=1,
        subplot_titles=params,
        shared_xaxes=True
    )
    
    for i, param in enumerate(params, 1):
        fig.add_trace(
            go.Scatter(
                x=data['timestamp'],
                y=data[param],
                name=param,
                line=dict(width=2)
            ),
            row=i, col=1
        )
        
        # Add threshold lines if applicable
        if param == 'ph':
            fig.add_hline(y=6.5, line_dash="dash", line_color="red", row=i, col=1)
            fig.add_hline(y=8.5, line_dash="dash", line_color="red", row=i, col=1)
        elif param == 'dissolved_oxygen':
            fig.add_hline(y=5, line_dash="dash", line_color="red", row=i, col=1)
        elif param == 'turbidity':
            fig.add_hline(y=5, line_dash="dash", line_color="red", row=i, col=1)
    
    fig.update_layout(
        height=300*len(params),
        title_text="Water Quality Parameters Over Time",
        showlegend=True
    )
    
    fig.show()

def plot_quality_distribution(data):
    """Plot distribution of water quality scores"""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Score distribution
    axes[0, 0].hist(data['quality_score'], bins=30, edgecolor='black', alpha=0.7)
    axes[0, 0].set_title('Distribution of Quality Scores')
    axes[0, 0].set_xlabel('Quality Score')
    axes[0, 0].set_ylabel('Frequency')
    
    # Category distribution
    category_counts = data['quality_category'].value_counts()
    colors = ['green' if c == 'Good' else 'orange' if c == 'Moderate' else 'red' 
              for c in category_counts.index]
    axes[0, 1].bar(category_counts.index, category_counts.values, color=colors, alpha=0.7)
    axes[0, 1].set_title('Quality Category Distribution')
    axes[0, 1].set_xlabel('Category')
    axes[0, 1].set_ylabel('Count')
    
    # Correlation heatmap
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    corr_matrix = data[numeric_cols].corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                ax=axes[1, 0], cbar_kws={'label': 'Correlation'})
    axes[1, 0].set_title('Parameter Correlations')
    
    # Parameter vs Quality scatter
    axes[1, 1].scatter(data['ph'], data['quality_score'], alpha=0.5)
    axes[1, 1].set_title('pH vs Quality Score')
    axes[1, 1].set_xlabel('pH')
    axes[1, 1].set_ylabel('Quality Score')
    
    plt.tight_layout()
    plt.show()

def plot_forecast_vs_actual(dates, forecast, actual, title="Forecast vs Actual"):
    """Plot forecast vs actual values"""
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=actual,
        mode='lines',
        name='Actual',
        line=dict(color='blue', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=forecast,
        mode='lines',
        name='Forecast',
        line=dict(color='red', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Time',
        yaxis_title='Value',
        hovermode='x unified'
    )
    
    fig.show()