
# Hierarchical Clustering for Customer Data
## Overview
This project applies **Agglomerative Hierarchical Clustering  to segment **100 customers** into **3 meaningful groups** based on demographic and behavioral attributes. The goal is to support **targeted marketing and business decision-making** through data-driven customer insights.

## Dataset & Features
- **Customers:** 100
- **Features:** Age, Annual Income, Spending Score
- **Preprocessing:** Feature scaling using StandardScaler

## Clustering Approach
- **Algorithm:** Hierarchical Clustering (Agglomerative)
- **Linkage Method:** Ward (minimizes within-cluster variance)
- **Number of Clusters:** 3 (selected using dendrogram analysis)

## Customer Segments
| Cluster | Avg Age | Avg Income | Avg Spending | Profile |
|-------|---------|------------|--------------|---------|
| 0 | ~30 | $58K | 18 | Young Conservative |
| 1 | ~52 | $104K | 35 | Mature Conservative |
| 2 | ~42 | $64K | 71 | Middle-Aged Spender |

## Key Insights
- Clear and natural separation between customer groups
- Spending behavior varies significantly across income and age
- Clusters translate directly into actionable marketing strategies

## Business Applications
- Personalized marketing campaigns
- Improved customer retention strategies
- Data-backed segmentation for revenue optimization

## Visual Outputs
- Dendrogram (cluster hierarchy)
- Income vs Spending Score (cluster-wise)
- Age vs Income (cluster-wise)
- Feature distribution boxplots

## Technology Stack
- Python 3.8+
- NumPy, Pandas
- Scikit-learn, SciPy
- Matplotlib, Seaborn

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook Customer_Segmentation_Clustering.ipynb
# or
python Customer_Segmentation_Clustering.py
```

## Project Status
- Clustering completed and validated
- Insights ready for immediate business use

## Author
Atharv Nikam  
Machine Learning Project 
CreateD for NavioTech Solutions

.
