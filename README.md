# Household Energy Consumption Clustering (PCA + KMeans)

## Business Problem
Energy providers and building managers often need to understand **different consumption patterns** across households to:
- identify high-usage segments,
- target energy-efficiency programs,
- prioritize load-management actions, and
- communicate personalized recommendations rather than using “one-size-fits-all” messaging.

This project treats consumption records as “customers” and performs **unsupervised segmentation** to group similar usage behaviors.

## Decisions Supported
Based on the resulting clusters (segments), a stakeholder could:
1. **Target interventions** (e.g., efficiency tips, device upgrades, rebates) specifically to the highest-consumption clusters.
2. **Design tiered communication**: different messaging for low, medium, and high consumption groups.
3. **Prioritize monitoring**: focus anomaly detection or audits on clusters that show consistently high average demand.
4. **Plan capacity / demand response**: identify segments more likely to benefit from peak-shaving programs.

## What Insights Matter (Actionable Outputs)
The most important output is the **cluster profiling table**, especially:
- the **mean `Global_active_power` per cluster** (used to rank clusters from low → high consumption),
- cluster sizes (how many records fall into each segment),
- and how separated the clusters are (validated by Silhouette Score).

In practice, this allows a simple segmentation narrative:
- “Cluster A: consistently low usage”
- “Cluster B: moderate usage”
- “Cluster C: high usage (priority segment)”

These insights translate clustering into an interpretable summary that supports decision-making.

## Dataset
**Individual Household Electric Power Consumption (UCI)**
- Source: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
- File expected locally: `household_power_consumption.txt` (not committed to this repo)
