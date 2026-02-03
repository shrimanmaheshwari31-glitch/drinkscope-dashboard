import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="DrinkScope", layout="wide")

# Orange theme
st.markdown("""
<style>
body {
    background-color: #fff4e6;
    color: black;
}

.stApp {
    background-color: #fff4e6;
    color: black;
}

h1, h2, h3, h4, h5, h6, p, label, div {
    color: black !important;
}

[data-testid="stSidebar"] {
    background-color: #ffd699;
}

[data-testid="stMetricValue"] {
    color: black;
}

[data-testid="stMetricLabel"] {
    color: black;
}
</style>
""", unsafe_allow_html=True)

# Load data
df = pd.read_csv("ML-P3-drinks.csv")

st.title("🍊 DrinkScope – Global Alcohol Analytics")
st.markdown("**A visual intelligence system for global drinking behavior**")

# Sidebar
st.sidebar.header("Filter")
continent = st.sidebar.multiselect(
    "Select Continent",
    df['continent'].dropna().unique(),
    default=df['continent'].dropna().unique()
)

filtered_df = df[df['continent'].isin(continent)]

# KPI Cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("🍺 Beer Avg", round(filtered_df['beer_servings'].mean(),2))
c2.metric("🍷 Wine Avg", round(filtered_df['wine_servings'].mean(),2))
c3.metric("🥃 Spirit Avg", round(filtered_df['spirit_servings'].mean(),2))
c4.metric("🔥 Alcohol Avg", round(filtered_df['total_litres_of_pure_alcohol'].mean(),2))

# Country selector
country = st.selectbox("Select a Country", filtered_df['country'])
country_data = filtered_df[filtered_df['country'] == country]

# Bar chart
st.subheader("🍹 Drink Breakdown")
fig1 = px.bar(
    country_data.melt(id_vars=["country"],
    value_vars=["beer_servings","wine_servings","spirit_servings"]),
    x="variable", y="value",
    color="variable",
    template="plotly_white"
)
st.plotly_chart(fig1, use_container_width=True)

# Scatter Plot
st.subheader("📊 Drinking Relationships")
fig2 = px.scatter(filtered_df,
    x="beer_servings",
    y="total_litres_of_pure_alcohol",
    size="spirit_servings",
    color="continent",
    hover_name="country"
)
st.plotly_chart(fig2, use_container_width=True)

# Box Plot
st.subheader("📦 Distribution of Alcohol Types")
fig3 = px.box(filtered_df,
    y=["beer_servings","wine_servings","spirit_servings"],
    template="plotly_white"
)
st.plotly_chart(fig3, use_container_width=True)

# Top Drinkers
st.subheader("🏆 Top 10 Highest Alcohol Consumers")
top = filtered_df.sort_values("total_litres_of_pure_alcohol", ascending=False).head(10)
fig4 = px.bar(top, x="country", y="total_litres_of_pure_alcohol", color="country")
st.plotly_chart(fig4, use_container_width=True)

# Heatmap
st.subheader("🔥 Correlation Heatmap")
corr = filtered_df[["beer_servings","wine_servings","spirit_servings","total_litres_of_pure_alcohol"]]

fig5, ax = plt.subplots()
sns.heatmap(corr.corr(), annot=True, cmap="Oranges")
st.pyplot(fig5)

# Prediction
st.subheader("🔮 Alcohol Predictor")
beer = st.slider("Beer Servings",0,400,100)
wine = st.slider("Wine Servings",0,400,100)
spirit = st.slider("Spirit Servings",0,400,100)

prediction = round(beer*0.03 + wine*0.04 + spirit*0.05,2)
st.success(f"Predicted Alcohol Consumption: {prediction} litres")

