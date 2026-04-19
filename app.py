import sqlite3
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="SwiftRide Analytics", page_icon="🚗", layout="wide")

DB_PATH = "swiftride.db"

@st.cache_data(ttl=60)
def query(sql):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(sql, conn)
    conn.close()
    return df

st.sidebar.title("🚗 SwiftRide Analytics")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", ["📊 Executive Overview","🗺️ Trip Analytics","🏆 Driver Performance","🤖 ML Fare Predictor"])
st.sidebar.markdown("---")
st.sidebar.caption("🇵🇰 SwiftRide · Pakistan's Ride-Sharing Leader")

if page == "📊 Executive Overview":
    st.title("📊 Executive Overview")
    st.markdown("High-level performance snapshot across the entire SwiftRide network.")
    st.markdown("---")
    kpi_df = query("""
        SELECT
            SUM(fare_pkr) AS total_revenue,
            COUNT(trip_id) AS total_trips,
            SUM(CASE WHEN status='completed' THEN 1 ELSE 0 END) AS completed_trips,
            AVG(CASE WHEN status='completed' THEN fare_pkr END) AS avg_fare
        FROM trips
    """)
    total_revenue = kpi_df["total_revenue"].iloc[0] or 0
    total_trips = int(kpi_df["total_trips"].iloc[0] or 0)
    completed_trips = int(kpi_df["completed_trips"].iloc[0] or 0)
    completion_rate = (completed_trips / total_trips * 100) if total_trips else 0
    avg_fare = kpi_df["avg_fare"].iloc[0] or 0
    k1,k2,k3,k4,k5 = st.columns(5)
    k1.metric("💰 Total Revenue", f"PKR {total_revenue:,.0f}", help="Total revenue from all trips")
    k2.metric("🚗 Total Trips", f"{total_trips:,}")
    k3.metric("✅ Completed Trips", f"{completed_trips:,}")
    k4.metric("📈 Completion Rate", f"{completion_rate:.1f}%")
    k5.metric("🧾 Average Fare", f"PKR {avg_fare:,.0f}")
    st.markdown("---")
    st.subheader("Monthly Revenue Trend")
    monthly_df = query("""
        SELECT substr(trip_date,1,7) AS month, SUM(fare_pkr) AS revenue
        FROM trips WHERE status='completed'
        GROUP BY month ORDER BY month
    """)
    fig = px.line(monthly_df, x="month", y="revenue", markers=True, color_discrete_sequence=["#00C9A7"])
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#e5e5e5"))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    col1,col2 = st.columns(2)
    with col1:
        st.subheader("Trips by City")
        df = query("SELECT c.city_name, COUNT(t.trip_id) AS trips FROM trips t JOIN cities c ON t.city_id=c.city_id GROUP BY c.city_name ORDER BY trips DESC")
        fig = px.bar(df, x="trips", y="city_name", orientation="h", color="trips", color_continuous_scale="Teal")
        fig.update_layout(coloraxis_showscale=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Fleet Mix by Vehicle Type")
        df = query("SELECT vehicle_type, COUNT(*) AS count FROM trips GROUP BY vehicle_type")
        fig = px.pie(df, names="vehicle_type", values="count", hole=0.4, color_discrete_sequence=px.colors.qualitative.Safe)
        fig.update_traces(textposition="inside", textinfo="percent+label")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    st.subheader("City-Level Summary")
    df = query("""
        SELECT c.city_name AS City, COUNT(t.trip_id) AS "Total Trips",
        SUM(CASE WHEN t.status='completed' THEN 1 ELSE 0 END) AS Completed,
        ROUND(AVG(t.fare_pkr),0) AS "Avg Fare (PKR)",
        ROUND(SUM(t.fare_pkr),0) AS "Revenue (PKR)"
        FROM trips t JOIN cities c ON t.city_id=c.city_id
        GROUP BY c.city_name ORDER BY "Revenue (PKR)" DESC
    """)
    st.dataframe(df, use_container_width=True, hide_index=True)

elif page == "🗺️ Trip Analytics":
    st.title("🗺️ Trip Analytics")
    st.markdown("---")
    st.subheader("Trip Demand Heatmap (Hour × Day of Week)")
    df = query("SELECT trip_hour AS hour, day_of_week AS dow, COUNT(*) AS trips FROM trips GROUP BY trip_hour, day_of_week")
    day_labels = ["Sun","Mon","Tue","Wed","Thu","Fri","Sat"]
    pivot = df.pivot_table(index="dow", columns="hour", values="trips", fill_value=0)
    pivot.index = [day_labels[int(i)] for i in pivot.index]
    fig = go.Figure(data=go.Heatmap(z=pivot.values, x=[f"{h:02d}:00" for h in pivot.columns], y=pivot.index, colorscale="Teal"))
    fig.update_layout(xaxis_title="Hour", yaxis_title="Day", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", height=350)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    col1,col2 = st.columns(2)
    with col1:
        st.subheader("Avg Fare by Vehicle Type")
        df = query("SELECT vehicle_type, ROUND(AVG(fare_pkr),0) AS avg_fare FROM trips WHERE status='completed' GROUP BY vehicle_type ORDER BY avg_fare DESC")
        fig = px.bar(df, x="vehicle_type", y="avg_fare", color="vehicle_type", color_discrete_sequence=px.colors.qualitative.Safe)
        fig.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", yaxis=dict(gridcolor="#e5e5e5"))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Fare vs Distance (sample 500)")
        df = query("SELECT distance_km, fare_pkr AS fare, vehicle_type FROM trips WHERE status='completed' ORDER BY RANDOM() LIMIT 500")
        fig = px.scatter(df, x="distance_km", y="fare", color="vehicle_type", opacity=0.6, color_discrete_sequence=px.colors.qualitative.Safe)
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", yaxis=dict(gridcolor="#e5e5e5"), xaxis=dict(gridcolor="#e5e5e5"))
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    st.subheader("Peak vs Off-Peak Average Fare by Vehicle Type")
    df = query("""
        SELECT vehicle_type,
        CASE WHEN is_peak_hour=1 THEN 'Peak' ELSE 'Off-Peak' END AS period,
        ROUND(AVG(fare_pkr),0) AS avg_fare
        FROM trips WHERE status='completed'
        GROUP BY vehicle_type, period
    """)
    fig = px.bar(df, x="vehicle_type", y="avg_fare", color="period", barmode="group", color_discrete_map={"Peak":"#FF6B6B","Off-Peak":"#00C9A7"})
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", yaxis=dict(gridcolor="#e5e5e5"))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    st.subheader("Rain Impact on Fares")
    df = query("SELECT is_raining, ROUND(AVG(fare_pkr),0) AS avg_fare, COUNT(*) AS trips FROM trips WHERE status='completed' GROUP BY is_raining")
    if len(df)==2:
        rain_row = df[df["is_raining"]==1].iloc[0]
        dry_row  = df[df["is_raining"]==0].iloc[0]
        diff = rain_row["avg_fare"] - dry_row["avg_fare"]
        pct  = (diff/dry_row["avg_fare"]*100) if dry_row["avg_fare"] else 0
        r1,r2,r3 = st.columns(3)
        r1.metric("☀️ Avg Fare (Dry)", f"PKR {dry_row['avg_fare']:,.0f}")
        r2.metric("🌧️ Avg Fare (Rain)", f"PKR {rain_row['avg_fare']:,.0f}", f"+{diff:,.0f} PKR")
        r3.metric("📈 Rain Surge %", f"{pct:.1f}%")
        st.info(f"Rides during rain cost PKR {diff:,.0f} more ({pct:.1f}% higher) than dry weather.")
    else:
        st.warning("Not enough rain data.")

elif page == "🏆 Driver Performance":
    st.title("🏆 Driver Performance")
    st.markdown("---")
    st.subheader("Top 10 Drivers Leaderboard")
    df = query("""
        SELECT d.name AS Driver, c.city_name AS City, d.vehicle_type AS "Vehicle Type",
        ROUND(SUM(t.fare_pkr),0) AS "Total Earnings (PKR)",
        ROUND(AVG(r.rider_rating_given),2) AS "Avg Rating",
        ROUND(100.0*SUM(CASE WHEN t.status='completed' THEN 1 ELSE 0 END)/COUNT(t.trip_id),1) AS "Completion Rate (%)"
        FROM drivers d
        JOIN trips t ON t.driver_id=d.driver_id
        JOIN reviews r ON r.trip_id=t.trip_id
        JOIN cities c ON c.city_id=d.city_id
        WHERE t.status='completed'
        GROUP BY d.driver_id
        ORDER BY "Total Earnings (PKR)" DESC LIMIT 10
    """)
    styled = df.style.background_gradient(subset=["Total Earnings (PKR)","Avg Rating","Completion Rate (%)"], cmap="Greens")
    st.dataframe(styled, use_container_width=True, hide_index=True)
    st.markdown("---")
    col1,col2 = st.columns(2)
    with col1:
        st.subheader("Avg Rating by City")
        df = query("SELECT c.city_name, ROUND(AVG(r.rider_rating_given),2) AS avg_rating FROM reviews r JOIN trips t ON r.trip_id=t.trip_id JOIN cities c ON t.city_id=c.city_id GROUP BY c.city_name ORDER BY avg_rating DESC")
        fig = px.bar(df, x="city_name", y="avg_rating", color="avg_rating", color_continuous_scale="RdYlGn", range_color=[3.5,5.0])
        fig.update_layout(coloraxis_showscale=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", yaxis=dict(gridcolor="#e5e5e5", range=[0,5.5]))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Avg Earnings per Trip by Vehicle Type")
        df = query("SELECT vehicle_type, ROUND(AVG(fare_pkr),0) AS avg_earnings FROM trips WHERE status='completed' GROUP BY vehicle_type ORDER BY avg_earnings DESC")
        fig = px.bar(df, x="vehicle_type", y="avg_earnings", color="vehicle_type", color_discrete_sequence=px.colors.qualitative.Safe)
        fig.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", yaxis=dict(gridcolor="#e5e5e5"))
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    st.subheader("Active Drivers per Month")
    df = query("SELECT substr(trip_date,1,7) AS month, COUNT(DISTINCT driver_id) AS active_drivers FROM trips WHERE status='completed' GROUP BY month ORDER BY month")
    fig = px.line(df, x="month", y="active_drivers", markers=True, color_discrete_sequence=["#845EC2"])
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#e5e5e5"))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    st.subheader("Rating Distribution")
    df = query("SELECT rider_rating_given AS rating FROM reviews")
    fig = px.histogram(df, x="rating", nbins=20, color_discrete_sequence=["#00C9A7"])
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", yaxis=dict(gridcolor="#e5e5e5"), bargap=0.05)
    st.plotly_chart(fig, use_container_width=True)

elif page == "🤖 ML Fare Predictor":
    st.title("🤖 ML Fare Predictor")
    st.markdown("---")
    @st.cache_data(ttl=300)
    def load_ml_data():
        return query("""
            SELECT distance_km, duration_mins, is_peak_hour, is_raining,
            surge_multiplier, day_of_week, trip_hour, vehicle_type, fare_pkr AS fare
            FROM trips WHERE status='completed' AND fare_pkr IS NOT NULL AND distance_km IS NOT NULL AND duration_mins IS NOT NULL
        """)
    @st.cache_data(ttl=300)
    def train_model(df):
        df_enc = pd.get_dummies(df, columns=["vehicle_type"], prefix="vtype")
        feature_cols = [c for c in df_enc.columns if c != "fare"]
        X = df_enc[feature_cols].astype(float)
        y = df_enc["fare"].astype(float)
        X_train,X_test,y_train,y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2   = r2_score(y_test, y_pred)
        mae  = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        imp = pd.DataFrame({"Feature": feature_cols, "Importance": model.feature_importances_}).sort_values("Importance", ascending=False)
        return model, feature_cols, r2, mae, rmse, imp, y_test, y_pred
    with st.spinner("Training model..."):
        raw_df = load_ml_data()
        vehicle_types = sorted(raw_df["vehicle_type"].unique().tolist())
        model, feature_cols, r2, mae, rmse, imp, y_test, y_pred = train_model(raw_df)
    st.subheader("Model Performance")
    m1,m2,m3 = st.columns(3)
    m1.metric("R² Score", f"{r2:.4f}")
    m2.metric("MAE", f"PKR {mae:,.1f}")
    m3.metric("RMSE", f"PKR {rmse:,.1f}")
    st.markdown("---")
    st.subheader("Feature Importance")
    fig = px.bar(imp.head(12), x="Importance", y="Feature", orientation="h", color="Importance", color_continuous_scale="Teal")
    fig.update_layout(coloraxis_showscale=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", yaxis=dict(autorange="reversed"), height=380)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    st.subheader("🎯 Live Fare Predictor")
    lc,rc = st.columns(2)
    with lc:
        sel_vehicle  = st.selectbox("Vehicle Type", vehicle_types)
        sel_distance = st.slider("Distance (km)", 0.5, 50.0, 8.0, 0.5)
        sel_hour     = st.slider("Trip Hour (0-23)", 0, 23, 9)
        sel_dow      = st.selectbox("Day of Week", options=[0,1,2,3,4,5,6], format_func=lambda x: ["Sun","Mon","Tue","Wed","Thu","Fri","Sat"][x], index=1)
        sel_raining  = st.toggle("Is Raining?", value=False)
    is_peak      = int(sel_hour in [7,8,9,17,18,19,20])
    surge        = 1.3 if is_peak else (1.2 if sel_raining else 1.0)
    est_duration = round(sel_distance * 4, 1)
    with rc:
        st.markdown("#### Derived Inputs")
        st.info(f"**Is Peak Hour:** {'✅ Yes' if is_peak else '❌ No'}  \n**Surge Multiplier:** {surge:.1f}×  \n**Estimated Duration:** {est_duration} mins")
    input_dict = {"distance_km": sel_distance, "duration_mins": est_duration, "is_peak_hour": is_peak, "is_raining": int(sel_raining), "surge_multiplier": surge, "day_of_week": sel_dow, "trip_hour": sel_hour}
    for vt in vehicle_types:
        input_dict[f"vtype_{vt}"] = int(vt == sel_vehicle)
    input_row = pd.DataFrame([{fc: input_dict.get(fc, 0) for fc in feature_cols}])
    predicted_fare = model.predict(input_row.astype(float))[0]
    actual_avg = raw_df[raw_df["vehicle_type"]==sel_vehicle]["fare"].mean()
    diff_fare  = predicted_fare - actual_avg
    st.markdown("#### Prediction Result")
    pr1,pr2,pr3 = st.columns(3)
    pr1.metric("🚕 Predicted Fare", f"PKR {predicted_fare:,.0f}")
    pr2.metric("📊 Actual Avg Fare", f"PKR {actual_avg:,.0f}")
    pr3.metric("Δ vs Avg", f"PKR {diff_fare:+,.0f}")
    st.markdown("---")
    st.subheader("Actual vs Predicted Fare (Test Set)")
    ap_df = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred})
    fig = px.scatter(ap_df, x="Actual", y="Predicted", opacity=0.4, color_discrete_sequence=["#845EC2"])
    min_val = float(min(ap_df["Actual"].min(), ap_df["Predicted"].min()))
    max_val = float(max(ap_df["Actual"].max(), ap_df["Predicted"].max()))
    fig.add_shape(type="line", x0=min_val, y0=min_val, x1=max_val, y1=max_val, line=dict(color="#FF6B6B", width=2, dash="dash"))
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", xaxis=dict(gridcolor="#e5e5e5"), yaxis=dict(gridcolor="#e5e5e5"), height=450)
    st.plotly_chart(fig, use_container_width=True)
