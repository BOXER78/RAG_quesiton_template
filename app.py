import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set streamil Config
st.set_page_config(page_title="Linear Regression Interactive", layout="wide")

st.title("Interactive Visualization of Linear Regression 📈")

# ----------- State & Callbacks -----------
if 'gradient_m' not in st.session_state:
    st.session_state.gradient_m = 0.0
if 'gradient_b' not in st.session_state:
    st.session_state.gradient_b = 0.0

# ----------- Data Generation -----------
@st.cache_data
def generate_data(n_samples, noise, outliers):
    np.random.seed(42)
    # Ground truth: y = 3x + 10
    X = np.linspace(0, 10, n_samples)
    y_true = 3 * X + 10
    
    y = y_true + np.random.normal(0, noise, n_samples)
    
    if outliers > 0:
        # Add random extreme outliers
        outlier_indices = np.random.choice(n_samples, outliers, replace=False)
        for idx in outlier_indices:
            # Shift them randomly up or down significantly
            y[idx] += np.random.choice([-1, 1]) * np.random.uniform(20, 50)
            
    return X, y

# ----------- Sidebar Controls -----------
st.sidebar.header("Dataset Configuration")
n_samples = st.sidebar.slider("Number of Points", 10, 100, 40)
noise = st.sidebar.slider("Noise Level", 0.0, 20.0, 5.0)
outliers = st.sidebar.slider("Number of Outliers", 0, 10, 0)

X_data, y_data = generate_data(n_samples, noise, outliers)

st.sidebar.markdown("---")
st.sidebar.header("Model Parameters")
m = st.sidebar.slider("Slope (m)", -10.0, 15.0, 0.0, step=0.1)
b = st.sidebar.slider("Intercept (b)", -20.0, 50.0, 0.0, step=0.1)

st.sidebar.markdown("---")
st.sidebar.header("Gradient Descent Settings")
learning_rate = st.sidebar.slider("Learning Rate (\u03b1)", 0.0001, 0.05, 0.005, step=0.0001, format="%.4f")
num_iterations = st.sidebar.slider("Iterations per Step", 1, 50, 10)

# Computing metrics
y_pred = m * X_data + b
residuals = y_data - y_pred
mse = np.mean(residuals**2)

# ----------- Main Tabs -----------
tabs = st.tabs([
    "1. Data & Line Fit",
    "2. Error Visualization",
    "3. Loss Landscape",
    "4. Gradient Descent",
    "5. Learning Rate Exp",
    "6. Noise & Outliers"
])

# Utility function for base scatter
def get_base_scatter():
    return go.Scatter(x=X_data, y=y_data, mode='markers', name='Data',
                      marker=dict(color='#3b82f6', size=9, opacity=0.8, line=dict(width=1, color='DarkSlateGrey')))

def get_line_plot(slope, intercept, name="Fit", color="#ef4444", dash=None):
    x_line = np.array([min(X_data)-1, max(X_data)+1])
    y_line = slope * x_line + intercept
    return go.Scatter(x=x_line, y=y_line, mode='lines', name=name,
                      line=dict(color=color, width=3, dash=dash))

with tabs[0]:
    st.header("1. Data Distribution & Line Fitting")
    st.info("**Concept:** Linear Regression assumes a linear relationship $y = mx + b$. This is our hypothesis space - we want to find the best possible line that explains our data points.")
    
    fig = go.Figure()
    fig.add_trace(get_base_scatter())
    fig.add_trace(get_line_plot(m, b, name=f"Candidate y = {m:.2f}x + {b:.2f}"))
    fig.update_layout(title="Scatter Plot with Interactive Fit", xaxis_title="Input Feature (X)", yaxis_title="Target Output (y)", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)
    
    st.success("**Takeaway:** Move the $m$ and $b$ sliders in the sidebar. Notice how the line rotates and shifts. A visual 'good fit' cuts directly through the middle of the scatter cluster.")

with tabs[1]:
    st.header("2. Error / Loss Function (MSE)")
    st.info("**Concept:** We algorithmically measure how 'bad' the line is using Mean Squared Error (MSE). The model's objective is to minimize these residual errors.")
    
    st.metric("Current Mean Squared Error (MSE)", f"{mse:.2f}")
    
    fig2 = go.Figure()
    fig2.add_trace(get_base_scatter())
    fig2.add_trace(get_line_plot(m, b))
    
    # Add vertical residual lines
    for i in range(len(X_data)):
        fig2.add_shape(type="line",
                       x0=X_data[i], y0=y_data[i],
                       x1=X_data[i], y1=y_pred[i],
                       line=dict(color="#9ca3af", width=1.5, dash="dot"),
                       layer="below")
                       
    fig2.update_layout(title="Residuals (Errors) Visualization", xaxis_title="X", yaxis_title="y", template="plotly_white", showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)
    
    st.success("**Takeaway:** The gray dotted lines denote the errors between your hypothesis and reality. Squaring these errors heavily penalizes lines that let any point stray too far away.")

with tabs[2]:
    st.header("3. Loss Surface (Parameter Space)")
    st.info("**Concept:** Using math, we compute what the Error (MSE) would be for *every* possible combination of $(m, b)$. This creates an optimization landscape forming a convex bowl. The global minimum is at the very bottom.")
    
    # Generate Grid
    m_grid = np.linspace(-5, 10, 40)
    b_grid = np.linspace(-10, 30, 40)
    M, B = np.meshgrid(m_grid, b_grid)
    
    # Vectorized MSE calculation for surface
    Z = np.zeros_like(M)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
             preds = M[i,j] * X_data + B[i,j]
             Z[i,j] = np.mean((y_data - preds)**2)
             
    fig3 = make_subplots(rows=1, cols=2, specs=[[{'type': 'contour'}, {'type': 'surface'}]],
                         subplot_titles=("2D Contour Top-Down", "3D Loss Surface basin"))
                         
    fig3.add_trace(go.Contour(x=m_grid, y=b_grid, z=Z, colorscale='Viridis', contours_coloring='lines', showscale=False), row=1, col=1)
    
    # Add current position
    fig3.add_trace(go.Scatter(x=[m], y=[b], mode='markers', marker=dict(color='red', size=12, symbol='x'), name='Current (m,b)'), row=1, col=1)

    fig3.add_trace(go.Surface(x=m_grid, y=b_grid, z=Z, colorscale='Viridis', opacity=0.85, showscale=True), row=1, col=2)
    
    # Mark Point on 3D (clip MSE so pointer isn't ridiculously high if user makes terrible fit)
    display_mse = min(mse, np.max(Z)) 
    fig3.add_trace(go.Scatter3d(x=[m], y=[b], z=[display_mse], mode='markers', marker=dict(color='red', size=8), name='Current (m,b)'), row=1, col=2)
    
    fig3.update_layout(height=600, showlegend=False, template="plotly_white")
    fig3.update_scenes(xaxis_title="Slope (m)", yaxis_title="Intercept (b)", zaxis_title="MSE")
    st.plotly_chart(fig3, use_container_width=True)
    
    st.success("**Takeaway:** The red marker tracks your sidebar values. You can mathematically verify your fit from Tab 1 by checking if your red marker has reached the exact center of the contour rings on the left.")

with tabs[3]:
    st.header("4. Gradient Descent Optimization")
    st.info("**Concept:** Machine Learning uses Gradient Descent to find that bowl's bottom. By calculating the partial derivatives (slope of the loss surface), it updates parameters by taking steps iteratively.")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.write("### Descent Controls")
        if st.button("Take Step(s) Downhill 🏃"):
            c_m = st.session_state.gradient_m
            c_b = st.session_state.gradient_b
            
            for _ in range(num_iterations):
                # Calculate Gradients
                preds = c_m * X_data + c_b
                res = y_data - preds
                dm = -2 * np.mean(X_data * res)
                db = -2 * np.mean(res)
                
                # Update Parameters
                c_m -= learning_rate * dm
                c_b -= learning_rate * db
                
            st.session_state.gradient_m = c_m
            st.session_state.gradient_b = c_b
            
        if st.button("Reset Position"):
             st.session_state.gradient_m = 0.0
             st.session_state.gradient_b = 0.0

        st.metric("Learned m (Slope)", f"{st.session_state.gradient_m:.4f}")
        st.metric("Learned b (Intercept)", f"{st.session_state.gradient_b:.4f}")
        
        gd_mse = np.mean((y_data - (st.session_state.gradient_m * X_data + st.session_state.gradient_b))**2)
        st.metric("Gradient Descent MSE", f"{gd_mse:.2f}")

    with col2:
        fig4 = go.Figure()
        fig4.add_trace(get_base_scatter())
        fig4.add_trace(get_line_plot(st.session_state.gradient_m, st.session_state.gradient_b, color="#10b981", name="Learned Fit"))
        fig4.update_layout(title="Learning Trajectory over Time", xaxis_title="X", yaxis_title="y", template="plotly_white")
        st.plotly_chart(fig4, use_container_width=True)
        
    st.success("**Takeaway:** Click 'Take Step(s) Downhill' and watch how the green line naturally converges towards the optimal layout. This process replicates how Neural Networks also learn their weights.")

with tabs[4]:
    st.header("5. Learning Rate & Convergence")
    st.info("**Concept:** The Learning Rate $\\alpha$ defines how extremely we update our parameters per step. Small $\\alpha$ guarantees convergence but is excruciatingly slow. Large $\\alpha$ causes exploding gradients (divergence).")
    
    st.write("Executing a 50-step gradient descent with three fixed rates... ")
    
    rates = {
        "Too Small (α = 0.0001)": 0.0001, 
        "Optimal (α = 0.005)": 0.005, 
        "Diverging / Too Large (α = 0.02)": 0.02
    }
    
    n_iters = 50
    loss_histories = {}
    
    for name, a in rates.items():
        tm, tb = 0.0, 0.0
        history = []
        for _ in range(n_iters):
             p = tm * X_data + tb
             r = y_data - p
             mse_val = np.mean(r**2)
             history.append(mse_val)
             dm = -2 * np.mean(X_data * r)
             db = -2 * np.mean(r)
             tm -= a * dm
             tb -= a * db
        loss_histories[name] = history

    fig5 = go.Figure()
    colors_lr = ["#3b82f6", "#10b981", "#ef4444"]
    
    for i, (name, hist) in enumerate(loss_histories.items()):
        fig5.add_trace(go.Scatter(y=hist, mode='lines+markers', name=name, marker=dict(color=colors_lr[i])))
        
    fig5.update_layout(title="Convergence Comparison (Log Scale)", 
                       xaxis_title="Descent Iteration Step", 
                       yaxis_title="MSE Loss", 
                       yaxis_type="log", 
                       template="plotly_white")
    st.plotly_chart(fig5, use_container_width=True)
    st.success("**Takeaway:** A properly tuned Learning Rate drops the loss quickly and smoothly plateaus (green). The red line indicates volatile mathematics overshooting the minimum of the bowl repeatedly.")

with tabs[5]:
    st.header("6. Effect of Noise & Outliers")
    st.info("**Concept:** Because we use Mean *Squared* Error, extreme outliers generate massive penalties. Ordinary Least Squares tries to heavily penalize huge residuals, drastically skewing the 'Best Fit' away from the bulk of the data.")
    
    # Calculate exact closed form OLS best fit using NumPy polyfit (which minimizes MSE)
    m_ols, b_ols = np.polyfit(X_data, y_data, 1)
    
    fig6 = go.Figure()
    fig6.add_trace(get_base_scatter())
    fig6.add_trace(get_line_plot(3.0, 10.0, name="True Underlying Relation", color="#10b981"))
    fig6.add_trace(get_line_plot(m_ols, b_ols, name="OLS Best Fit computed", color="#8b5cf6", dash="dash"))
    
    fig6.update_layout(title="Sensitivity to Dataset Anomalies", xaxis_title="X", yaxis_title="y", template="plotly_white")
    st.plotly_chart(fig6, use_container_width=True)
    
    st.success("**Takeaway:** Go to the sidebar and set **Number of Outliers** to 5. Notice how the dashed purple OLS line gets ripped away from the green Truth line just to accommodate a few rogue points. This demonstrates robustness failure.")

st.markdown("---")
st.markdown("*Built interactively for visualizing Fundamental Machine Learning theorems.*")