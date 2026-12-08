import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import date

st.set_page_config(page_title='Hotel Cancellation Predictor', page_icon='🏨', layout='wide')
st.title('🏨 Hotel Booking Cancellation Predictor')

MODEL_FILE = 'best_model.pkl'
FEATURE_FILE = 'feature_columns.json'
INFO_FILE = 'model_info.json'
DATA_FILE = 'dashboard_data.csv'


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE) if os.path.exists(MODEL_FILE) else None


@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE, parse_dates=['arrival_date']) if os.path.exists(DATA_FILE) else None


model = load_model()
feature_cols = json.load(open(FEATURE_FILE)) if os.path.exists(FEATURE_FILE) else None
info = json.load(open(INFO_FILE)) if os.path.exists(INFO_FILE) else None
data = load_data()

if model is None or feature_cols is None or info is None or data is None:
    st.error('❌ Missing file. Put best_model.pkl, feature_columns.json, model_info.json and dashboard_data.csv next to app.py.')
    st.stop()

# ----- Sidebar: selected model and its performance -----
st.sidebar.header('🤖 Selected model')
st.sidebar.success(info['model_name'])
st.sidebar.caption(info['trained_on'])
for metric, value in info['metrics'].items():
    st.sidebar.metric(metric, f'{value:.3f}')

tab1, tab2, tab3 = st.tabs(['📊 Booking Dashboard', '🔮 Predict Cancellation', '📈 Model Comparison'])

# =====================================================================
# TAB 1: DASHBOARD
# =====================================================================
with tab1:
    c1, c2 = st.columns(2)
    hotels = c1.multiselect('Hotel', sorted(data['hotel'].unique()), default=sorted(data['hotel'].unique()))
    years = c2.multiselect('Arrival year', sorted(data['arrival_date_year'].unique()),
                           default=sorted(data['arrival_date_year'].unique()))

    d = data[data['hotel'].isin(hotels) & data['arrival_date_year'].isin(years)]

    if d.empty:
        st.warning('No bookings for this selection.')
    else:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric('Bookings', f'{len(d):,}')
        k2.metric('Cancellation rate', f"{d['is_canceled'].mean():.1%}")
        k3.metric('Average daily rate', f"€{d['adr'].mean():.0f}")
        k4.metric('Average lead time', f"{d['lead_time'].mean():.0f} days")
        k5.metric('Average stay', f"{d['total_nights'].mean():.1f} nights")

        st.subheader('Bookings and cancellations by arrival month')
        monthly = d.groupby(d['arrival_date'].dt.to_period('M').dt.to_timestamp())['is_canceled'].agg(['size', 'sum'])
        monthly.columns = ['Bookings', 'Cancellations']
        st.line_chart(monthly)

        c1, c2 = st.columns(2)
        c1.subheader('Cancellation rate by deposit type')
        c1.bar_chart(d.groupby('deposit_type')['is_canceled'].mean().mul(100).rename('Cancel %'))
        c2.subheader('Cancellation rate by market segment')
        c2.bar_chart(d.groupby('market_segment')['is_canceled'].mean().mul(100).sort_values().rename('Cancel %'))

        c1, c2 = st.columns(2)
        bands = pd.cut(d['lead_time'], [-1, 7, 30, 90, 180, 365, 1000],
                       labels=['0-7', '8-30', '31-90', '91-180', '181-365', '365+'])
        c1.subheader('Cancellation rate by lead time (days)')
        c1.bar_chart(d.groupby(bands, observed=True)['is_canceled'].mean().mul(100).rename('Cancel %'))
        c2.subheader('Cancellation rate by country')
        c2.bar_chart(d.groupby('country_group')['is_canceled'].mean().mul(100).sort_values().rename('Cancel %'))

        st.subheader('Booking segments (K-Means clusters)')
        seg = d.groupby('cluster').agg(Bookings=('is_canceled', 'size'), Cancel_rate=('is_canceled', 'mean'),
                                       Lead_time=('lead_time', 'mean'), ADR=('adr', 'mean'),
                                       Nights=('total_nights', 'mean'), Guests=('total_guests', 'mean'),
                                       Special_requests=('total_of_special_requests', 'mean'))
        seg['Cancel_rate'] = (seg['Cancel_rate'] * 100).round(1)
        st.dataframe(seg.round(1), use_container_width=True)

# =====================================================================
# TAB 2: PREDICTION
# =====================================================================
with tab2:
    opt = info['options']
    st.subheader('Enter booking characteristics')

    with st.form('booking'):
        c1, c2, c3 = st.columns(3)

        hotel = c1.selectbox('Hotel', opt['hotel'])
        arrival = c1.date_input('Arrival date', value=date(2017, 8, 15))
        lead_time = c1.number_input('Lead time (days between booking and arrival)', 0, 800, 60)
        weekend_nights = c1.number_input('Weekend nights', 0, 20, 1)
        week_nights = c1.number_input('Week nights', 0, 50, 3)

        adults = c2.number_input('Adults', 1, 4, 2)
        children = c2.number_input('Children', 0, 3, 0)
        babies = c2.number_input('Babies', 0, 2, 0)
        meal = c2.selectbox('Meal plan', opt['meal'])
        country = c2.selectbox('Country', opt['country_group'], index=opt['country_group'].index('PRT'))
        adr = c2.number_input('Average daily rate (€)', 0.0, 1000.0, 100.0)

        market = c3.selectbox('Market segment', opt['market_segment'], index=opt['market_segment'].index('Online TA'))
        channel = c3.selectbox('Distribution channel', opt['distribution_channel'],
                               index=opt['distribution_channel'].index('TA/TO'))
        room = c3.selectbox('Reserved room type', opt['reserved_room_type'])
        deposit = c3.selectbox('Deposit type', opt['deposit_type'])
        customer = c3.selectbox('Customer type', opt['customer_type'], index=opt['customer_type'].index('Transient'))
        has_agent = c3.selectbox('Booked through an agent?', ['Yes', 'No'])

        c1, c2, c3 = st.columns(3)
        repeated = c1.selectbox('Repeated guest?', ['No', 'Yes'])
        prev_cancel = c1.number_input('Previous cancellations', 0, 30, 0)
        prev_ok = c2.number_input('Previous stays not cancelled', 0, 80, 0)
        changes = c2.number_input('Booking changes', 0, 20, 0)
        waiting = c3.number_input('Days on waiting list', 0, 400, 0)
        parking = c3.number_input('Car parking spaces', 0, 3, 0)
        requests = c3.number_input('Special requests', 0, 5, 0)

        submitted = st.form_submit_button('🔍 Predict cancellation', use_container_width=True)

    if submitted:
        if weekend_nights + week_nights == 0:
            st.error('A booking needs at least one night.')
            st.stop()

        raw = pd.DataFrame([{
            'hotel': hotel, 'lead_time': lead_time,
            'arrival_date_month': arrival.strftime('%B'),
            'arrival_date_week_number': int(arrival.isocalendar()[1]),
            'arrival_date_day_of_month': arrival.day,
            'stays_in_weekend_nights': weekend_nights, 'stays_in_week_nights': week_nights,
            'adults': adults, 'children': children, 'babies': babies, 'meal': meal,
            'country_group': country, 'market_segment': market, 'distribution_channel': channel,
            'is_repeated_guest': 1 if repeated == 'Yes' else 0,
            'previous_cancellations': prev_cancel, 'previous_bookings_not_canceled': prev_ok,
            'reserved_room_type': room, 'booking_changes': changes, 'deposit_type': deposit,
            'has_agent': 1 if has_agent == 'Yes' else 0, 'days_in_waiting_list': waiting,
            'customer_type': customer, 'adr': adr, 'required_car_parking_spaces': parking,
            'total_of_special_requests': requests
        }])

        # Same preprocessing as training
        X_pred = pd.get_dummies(raw, columns=info['cat_cols'], dtype=int)
        for c in feature_cols:
            if c not in X_pred.columns:
                X_pred[c] = 0
        X_pred = X_pred[feature_cols]

        prob = float(model.predict_proba(X_pred)[0][1])
        pred = int(prob >= 0.5)

        st.divider()
        c1, c2, c3 = st.columns(3)
        if pred == 1:
            c1.error('### ⚠️ Likely to CANCEL')
        else:
            c1.success('### ✅ Likely to STAY')
        c2.metric('Cancellation probability', f'{prob:.1%}')
        risk = 'High' if prob >= 0.6 else ('Medium' if prob >= 0.3 else 'Low')
        c3.metric('Risk level', risk)
        st.progress(prob)
        st.caption(f"Model: {info['model_name']} | ROC-AUC {info['metrics']['ROC-AUC']:.3f} | "
                   f"Accuracy {info['metrics']['Accuracy']:.3f} | Recall {info['metrics']['Recall']:.3f}")

        # ----- Business recommendations -----
        st.subheader('💼 Recommendations for the reservation manager')
        recs = []
        if risk == 'High':
            recs.append('Treat this room as likely to free up: include it in the overbooking allowance for these dates.')
            recs.append('Contact the guest 7-14 days before arrival to reconfirm the booking.')
        elif risk == 'Medium':
            recs.append('Send an automated reconfirmation email with an add-on offer (breakfast, parking, late check-out).')
        else:
            recs.append('Low risk: no action needed beyond the standard pre-arrival email.')

        if deposit == 'No Deposit' and prob >= 0.3:
            recs.append('No deposit is held: ask for a partial prepayment or offer a small discount for a non-refundable rate.')
        if deposit == 'Non Refund':
            recs.append('Non-refundable bookings in this data cancel very often: check that the payment has been collected.')
        if lead_time > 90:
            recs.append('Long lead time: schedule reminders at 60, 30 and 7 days before arrival.')
        if requests == 0:
            recs.append('No special requests: engage the guest (room preference, airport transfer) - guests with requests cancel less.')
        if prev_cancel > 0:
            recs.append('The guest has cancelled before: require a guarantee or deposit.')
        if market in ['Online TA', 'Groups']:
            recs.append(f'{market} bookings cancel more often: offer direct-booking benefits and monitor group pick-up dates.')
        if parking > 0 or repeated == 'Yes':
            recs.append('Parking request or repeat guest: strong commitment signal - prioritise for upgrades and loyalty perks.')

        for r in recs:
            st.write('- ' + r)

# =====================================================================
# TAB 3: MODEL COMPARISON
# =====================================================================
with tab3:
    st.subheader('All models on the same real test set')
    comp = pd.DataFrame(info['all_models']).set_index('Model')
    st.dataframe(comp.style.highlight_max(axis=0, color='#d4edda'), use_container_width=True)
    st.bar_chart(comp['ROC-AUC'])

    st.subheader(f"Top features of {info['model_name']}")
    st.bar_chart(pd.Series(info['top_features']).sort_values())
