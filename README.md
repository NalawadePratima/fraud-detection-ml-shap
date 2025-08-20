# fraud-detection-ml-shap
Fraudulent activities in financial transactions cause significant losses every year. This project focuses on building a fraud detection pipeline using Machine Learning with a strong focus on explainability (XAI) so decision-makers can trust the predictions. 

* Fraud Detection using Machine Learning & Explainability (SHAP + LightGBM)

 * Project Overview
 Built an ML pipeline to detect fraudulent transactions.  
 Used LightGBM Classifier for high performance on imbalanced data.  
 Applied SHAP (SHapley Additive exPlanations) for model explainability.  
 Visualized feature importance & individual prediction explanations.  



 * Tech Stack
 Python (Pandas, NumPy, Scikitlearn, Matplotlib, Seaborn)  
 LightGBM for classification  
 SHAP for explainability  
 Jupyter Notebook for experimentation  



 *Results
 Achieved high accuracy and precision while minimizing false negatives.  
 Visualized feature contribution using SHAP:  

![Feature Importance](outputs/feature_importance.png)  
![SHAP Summary Plot](outputs/shap_summary.png)  



 *Workflow

flowchart 
A [Data Collection] 
A > B[Data Preprocessing]
B > C[Feature Engineering]
C > D[Model Training (LightGBM)]
D > E[Model Evaluation]
E > F[Explainability (SHAP)]
F > G[Visual Insights & Results]
