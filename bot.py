from flask import Flask, request
import os
from dotenv import load_dotenvload_dotenv()

TOKEN = os.getenv('BOT_TOKEN')
API_KEY = os.getenv('API_KEY')
API_SECRET = os.getenv('API_SECRET')import os
import asyncio
import logging
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CommandHandler, CallbackQueryHandler, ContextTypes
import ccxt
from sklearn.ensemble import RandomForestClassifier
from ta.trend import MACD, EMAIndicator, SMAIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange

# تنظیمات لاگ
logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO)
logger = logging.getLogger(__name__)

# کلاس تحلیل‌گر تکنیکال
class TechnicalAnalyzer:
    def __init__(self):
        self.exchange = ccxt.binance({
            'enableRateLimit': True,
        })
    
    async def get_ohlcv_data(self, symbol, timeframe='1h', limit=500):
        """دریافت داده‌های قیمتی"""
        try:
            ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df
        except Exception as e:
            logger.error(f"خطا در دریافت داده: {e}")
            return None
    
    def calculate_indicators(self, df):
        """محاسبه اندیکاتورها"""
        # RSI
        rsi = RSIIndicator(df['close'], window=14)
        df['rsi'] = rsi.rsi()
        
        # MACD
        macd = MACD(df['close'])
        df['macd'] = macd.macd()
        df['macd_signal'] = macd.macd_signal()
        df['macd_diff'] = macd.macd_diff()
        
        # Bollinger Bands
        bollinger = BollingerBands(df['close'])
        df['bb_high'] = bollinger.bollinger_hband()
        df['bb_mid'] = bollinger.bollinger_mavg()
        df['bb_low'] = bollinger.bollinger_lband()
        
        # EMA
        ema_20 = EMAIndicator(df['close'], window=20)
        ema_50 = EMAIndicator(df['close'], window=50)
        df['ema_20'] = ema_20.ema_indicator()
        df['ema_50'] = ema_50.ema_indicator()
        
        # SMA
        sma_200 = SMAIndicator(df['close'], window=200)
        df['sma_200'] = sma_200.sma_indicator()
        
        # Stochastic
        stoch = StochasticOscillator(df['high'], df['low'], df['close'])
        df['stoch_k'] = stoch.stoch()
        df['stoch_d'] = stoch.stoch_signal()
        
        # ATR
        atr = AverageTrueRange(df['high'], df['low'], df['close'])
        df['atr'] = atr.average_true_range()
        
        return df
    
    def generate_signals(self, df):
        """تولید سیگنال‌های خرید و فروش"""
        latest = df.iloc[-1]
        signals = []
        score = 0
        
        # تحلیل RSI
        if latest['rsi'] < 30:
            signals.append("🟢 RSI در منطقه اشباع فروش (Oversold) - سیگنال خرید")
            score += 2
        elif latest['rsi'] > 70:
            signals.append("🔴 RSI در منطقه اشباع خرید (Overbought) - سیگنال فروش")
            score -= 2
        else:
            signals.append(f"🟡 RSI خنثی: {latest['rsi']:.2f}")
        
        # تحلیل MACD
        if latest['macd'] > latest['macd_signal'] and df.iloc[-2]['macd'] <= df.iloc[-2]['macd_signal']:
            signals.append("🟢 کراس صعودی MACD - سیگنال خرید قوی")
            score += 3
        elif latest['macd'] < latest['macd_signal'] and df.iloc[-2]['macd'] >= df.iloc[-2]['macd_signal']:
            signals.append("🔴 کراس نزولی MACD - سیگنال فروش قوی")
            score -= 3
        
        # تحلیل Bollinger Bands
        if latest['close'] < latest['bb_low']:
            signals.append("🟢 قیمت زیر باند پایین بولینگر - احتمال بازگشت صعودی")
            score += 1
        elif latest['close'] > latest['bb_high']:
            signals.append("🔴 قیمت بالای باند بالایی بولینگر - احتمال بازگشت نزولی")
            score -= 1
        
        # تحلیل EMA
        if latest['ema_20'] > latest['ema_50']:
            signals.append("🟢 EMA 20 بالاتر از EMA 50 - روند صعودی")
            score += 2
        else:
            signals.append("🔴 EMA 20 پایین‌تر از EMA 50 - روند نزولی")
            score -= 2
        
        # تحلیل Stochastic
        if latest['stoch_k'] < 20:
            signals.append("🟢 Stochastic در منطقه اشباع فروش")
            score += 1
        elif latest['stoch_k'] > 80:
            signals.append("🔴 Stochastic در منطقه اشباع خرید")
            score -= 1
        
        return signals, score
    
    def calculate_support_resistance(self, df):
        """محاسبه سطوح حمایت و مقاومت"""
        highs = df['high'].tail(50)
        lows = df['low'].tail(50)
        
        resistance = highs.quantile(0.95)
        support = lows.quantile(0.05)
        
        return support, resistance
    
    def calculate_stop_loss_take_profit(self, current_price, atr, direction='long'):
        """محاسبه حد ضرر و حد سود"""
        if direction == 'long':
            stop_loss = current_price - (2 * atr)
            take_profit_1 = current_price + (2 * atr)
            take_profit_2 = current_price + (3 * atr)
        else:  # short
            stop_loss = current_price + (2 * atr)
            take_profit_1 = current_price - (2 * atr)
            take_profit_2 = current_price - (3 * atr)
        
        return stop_loss, take_profit_1, take_profit_2
    
    async def predict_trend(self, df):
        """پیش‌بینی روند با استفاده از Machine Learning"""
        try:
            # آماده‌سازی داده‌ها برای مدل
            df['target'] = (df['close'].shift(-1) > df['close']).astype(int)
            df = df.dropna()
            
            features = ['rsi', 'macd', 'macd_signal', 'stoch_k', 'stoch_d']
            X = df[features].tail(200)
            y = df['target'].tail(200)
            
            # تقسیم داده‌ها
            split = int(len(X) * 0.8)
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]
            
            # آموزش مدل
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            
            # پیش‌بینی
            latest_features = df[features].iloc[-1:].values
            prediction = model.predict(latest_features)[0]
            probability = model.predict_proba(latest_features)[0]
            
            return {
                'direction': 'صعودی' if prediction == 1 else 'نزولی',
                'confidence': max(probability) * 100
            }
        except Exception as e:
            logger.error(f"خطا در پیش‌بینی: {e}")
            return None

# کلاس ربات تلگرام
class CryptoTradingBot:
    def __init__(self, token):
        self.token = token
        self.analyzer = TechnicalAnalyzer()
        self.monitoring_symbols = {}
        
    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """دستور شروع"""
        keyboard = [
            [InlineKeyboardButton("📊 تحلیل کامل", callback_data='analyze')],
            [InlineKeyboardButton("📈 نمودار قیمت", callback_data='chart')],
            [InlineKeyboardButton("🎯 سیگنال‌های فعال", callback_data='signals')],
            [InlineKeyboardButton("⚙️ تنظیمات", callback_data='settings')],
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        welcome_message = """
🤖 <b>ربات تحلیل و ترید کریپتو</b>

سلام! من یک ربات هوش مصنوعی برای تحلیل بازار کریپتو هستم.

<b>قابلیت‌های من:</b>
✅ تحلیل تکنیکال پیشرفته
✅ پیش‌بینی روند با AI
✅ محاسبه حد سود و ضرر
✅ مانیتورینگ 24/7
✅ سیگنال‌های خرید و فروش

<b>دستورات اصلی:</b>
/analyze BTC/USDT - تحلیل کامل
/price BTC/USDT - قیمت فعلی
/monitor BTC/USDT - نظارت مستمر
/stop BTC/USDT - توقف نظارت

یا از دکمه‌های زیر استفاده کنید 👇
        """
        
        await update.message.reply_text(welcome_message, parse_mode='HTML', reply_markup=reply_markup)
    
    async def analyze_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """تحلیل یک رمزارز"""
        if not context.args:
            await update.message.reply_text("⚠️ لطفا نام رمزارز را وارد کنید.\nمثال: /analyze BTC/USDT")
            return
        
        symbol = context.args[0].upper()
        await update.message.reply_text(f"🔄 در حال تحلیل {symbol}...\nلطفا چند لحظه صبر کنید...")
        
        try:
            # دریافت داده‌ها
            df_1h = await self.analyzer.get_ohlcv_data(symbol, '1h', 500)
            df_4h = await self.analyzer.get_ohlcv_data(symbol, '4h', 500)
            df_1d = await self.analyzer.get_ohlcv_data(symbol, '1d', 500)
            
            if df_1h is None:
                await update.message.reply_text("❌ خطا در دریافت داده‌ها. لطفا نام رمزارز را بررسی کنید.")
                return
            
            # محاسبه اندیکاتورها
            df_1h = self.analyzer.calculate_indicators(df_1h)
            df_4h = self.analyzer.calculate_indicators(df_4h)
            df_1d = self.analyzer.calculate_indicators(df_1d)
            
            # تولید سیگنال‌ها
            signals_1h, score_1h = self.analyzer.generate_signals(df_1h)
            signals_4h, score_4h = self.analyzer.generate_signals(df_4h)
            signals_1d, score_1d = self.analyzer.generate_signals(df_1d)
            
            # محاسبه حمایت و مقاومت
            support, resistance = self.analyzer.calculate_support_resistance(df_1h)
            
            # پیش‌بینی روند
            prediction = await self.analyzer.predict_trend(df_1h)
            
            # قیمت فعلی
            current_price = df_1h['close'].iloc[-1]
            atr = df_1h['atr'].iloc[-1]
            
            # محاسبه حد ضرر و سود
            direction = 'long' if score_1h > 0 else 'short'
            stop_loss, tp1, tp2 = self.analyzer.calculate_stop_loss_take_profit(current_price, atr, direction)
            
            # تعیین توصیه کلی
            total_score = score_1h + score_4h + score_1d
            if total_score >= 5:
                recommendation = "🟢 <b>خرید قوی (Strong Buy)</b>"
            elif total_score >= 2:
                recommendation = "🟢 <b>خرید (Buy)</b>"
            elif total_score >= -2:
                recommendation = "🟡 <b>خنثی (Neutral)</b>"
            elif total_score >= -5:
                recommendation = "🔴 <b>فروش (Sell)</b>"
            else:
                recommendation = "🔴 <b>فروش قوی (Strong Sell)</b>"
            
            # تهیه پیام نهایی
            message = f"""
📊 <b>تحلیل جامع {symbol}</b>
━━━━━━━━━━━━━━━━━━━━

💰 <b>قیمت فعلی:</b> ${current_price:,.2f}
📈 <b>مقاومت:</b> ${resistance:,.2f}
📉 <b>حمایت:</b> ${support:,.2f}

🎯 <b>توصیه کلی:</b> {recommendation}
📊 <b>امتیاز کلی:</b> {total_score}/15

🤖 <b>پیش‌بینی AI:</b>
• روند: {prediction['direction'] if prediction else 'نامشخص'}
• اطمینان: {prediction['confidence']:.1f}% {'' if prediction else ''}

━━━━━━━━━━━━━━━━━━━━
<b>📊 تحلیل تایم‌فریم 1 ساعته:</b>
امتیاز: {score_1h}/10

{chr(10).join(signals_1h)}

━━━━━━━━━━━━━━━━━━━━
<b>📊 تحلیل تایم‌فریم 4 ساعته:</b>
امتیاز: {score_4h}/10

{chr(10).join(signals_4h[:3])}

━━━━━━━━━━━━━━━━━━━━
<b>📊 تحلیل تایم‌فریم روزانه:</b>
امتیاز: {score_1d}/10

{chr(10).join(signals_1d[:3])}

━━━━━━━━━━━━━━━━━━━━
<b>💼 مدیریت سرمایه (برای معامله {direction.upper()}):</b>

🛑 <b>حد ضرر (Stop Loss):</b> ${stop_loss:,.2f}
   ریسک: {abs((current_price - stop_loss) / current_price * 100):.2f}%

🎯 <b>حد سود 1 (TP1):</b> ${tp1:,.2f}
   سود: {abs((tp1 - current_price) / current_price * 100):.2f}%

🎯 <b>حد سود 2 (TP2):</b> ${tp2:,.2f}
   سود: {abs((tp2 - current_price) / current_price * 100):.2f}%

⚠️ <b>ریسک به ریوارد:</b> 1:{abs((tp1 - current_price) / (current_price - stop_loss)):.2f}

━━━━━━━━━━━━━━━━━━━━
⏰ زمان تحلیل: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

⚠️ <b>توجه:</b> این تحلیل صرفا جنبه آموزشی دارد و نباید به عنوان توصیه سرمایه‌گذاری تلقی شود.
            """
            
            await update.message.reply_text(message, parse_mode='HTML')
            
        except Exception as e:
            logger.error(f"خطا در تحلیل: {e}")
            await update.message.reply_text(f"❌ خطا در تحلیل: {str(e)}")
    
    async def price_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """نمایش قیمت فعلی"""
        if not context.args:
            await update.message.reply_text("⚠️ لطفا نام رمزارز را وارد کنید.\nمثال: /price BTC/USDT")
            return
        
        symbol = context.args[0].upper()
        
        try:
            ticker = self.analyzer.exchange.fetch_ticker(symbol)
            
            change_24h = ticker['percentage']
            emoji = "📈" if change_24h > 0 else "📉"
            
            message = f"""
💰 <b>قیمت {symbol}</b>
━━━━━━━━━━━━━━━━

💵 قیمت فعلی: ${ticker['last']:,.2f}
{emoji} تغییر 24 ساعت: {change_24h:+.2f}%

📊 بالاترین 24h: ${ticker['high']:,.2f}
📊 پایین‌ترین 24h: ${ticker['low']:,.2f}
📊 حجم 24h: ${ticker['quoteVolume']:,.0f}

⏰ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            """
            
            await update.message.reply_text(message, parse_mode='HTML')
            
        except Exception as e:
            await update.message.reply_text(f"❌ خطا: {str(e)}")
    
    async def monitor_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """شروع نظارت مستمر"""
        if not context.args:
            await update.message.reply_text("⚠️ لطفا نام رمزارز را وارد کنید.\nمثال: /monitor BTC/USDT")
            return
        
        symbol = context.args[0].upper()
        chat_id = update.effective_chat.id
        
        if chat_id not in self.monitoring_symbols:
            self.monitoring_symbols[chat_id] = []
        
        if symbol not in self.monitoring_symbols[chat_id]:
            self.monitoring_symbols[chat_id].append(symbol)
            await update.message.reply_text(f"✅ نظارت بر {symbol} شروع شد.\n\n📊 هر ساعت تحلیل و سیگنال‌های جدید ارسال می‌شود.")
            
            # شروع نظارت
            context.job_queue.run_repeating(
                self.monitor_symbol,
                interval=3600,  # هر ساعت
                first=10,
                data={'chat_id': chat_id, 'symbol': symbol},
                name=f"{chat_id}_{symbol}"
            )
        else:
            await update.message.reply_text(f"⚠️ نظارت بر {symbol} قبلا فعال شده است.")
    
    async def monitor_symbol(self, context: ContextTypes.DEFAULT_TYPE):
        """نظارت دوره‌ای بر یک رمزارز"""
        chat_id = context.job.data['chat_id']
        symbol = context.job.data['symbol']
        
        try:
            df = await self.analyzer.get_ohlcv_data(symbol, '1h', 200)
            if df is None:
                return
            
            df = self.analyzer.calculate_indicators(df)
            signals, score = self.analyzer.generate_signals(df)
            current_price = df['close'].iloc[-1]
            
            if abs(score) >= 5:  # فقط سیگنال‌های قوی
                emoji = "🚀" if score > 0 else "⚠️"
                message = f"""
{emoji} <b>هشدار سیگنال برای {symbol}</b>

💰 قیمت: ${current_price:,.2f}
📊 امتیاز: {score}/10
🎯 وضعیت: {'خرید قوی' if score > 0 else 'فروش قوی'}

{chr(10).join(signals[:3])}

⏰ {datetime.now().strftime('%H:%M:%S')}
                """
                await context.bot.send_message(chat_id=chat_id, text=message, parse_mode='HTML')
        
        except Exception as e:
            logger.error(f"خطا در نظارت: {e}")
    
    async def stop_monitor_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """توقف نظارت"""
        if not context.args:
            await update.message.reply_text("⚠️ لطفا نام رمزارز را وارد کنید.\nمثال: /stop BTC/USDT")
            return
        
        symbol = context.args[0].upper()
        chat_id = update.effective_chat.id
        
        # حذف job
        job_name = f"{chat_id}_{symbol}"
        jobs = context.job_queue.get_jobs_by_name(job_name)
        for job in jobs:
            job.schedule_removal()
        
        if chat_id in self.monitoring_symbols and symbol in self.monitoring_symbols[chat_id]:
            self.monitoring_symbols[chat_id].remove(symbol)
            await update.message.reply_text(f"✅ نظارت بر {symbol} متوقف شد.")
        else:
            await update.message.reply_text(f"⚠️ نظارت بر {symbol} فعال نبود.")
    
    def run(self):
        """اجرای ربات"""
        app = Application.builder().token(self.token).build()
        
        # افزودن هندلرها
        app.add_handler(CommandHandler("start", self.start))
        app.add_handler(CommandHandler("analyze", self.analyze_command))
        app.add_handler(CommandHandler("price", self.price_command))
        app.add_handler(CommandHandler("monitor", self.monitor_command))
        app.add_handler(CommandHandler("stop", self.stop_monitor_command))
        
        logger.info("ربات شروع به کار کرد...")
        app.run_polling(allowed_updates=Update.ALL_TYPES)

# اجرای ربات
if __name__ == '__main__':
    # توکن ربات تلگرام خود را اینجا قرار دهید
    TELEGRAM_BOT_TOKEN = "YOUR_TELEGRAM_BOT_TOKEN_HERE"
    
    bot = CryptoTradingBot(TELEGRAM_BOT_TOKEN)
    bot.run()app = Flask(__name__)
bot_app = Application.builder().token(TOKEN).build()

# --- اضافه کردن هندلرها ---
bot_app.add_handler(CommandHandler("start", start))
bot_app.add_handler(CallbackQueryHandler(button_handler))

# --- Webhook ---
@app.route('/bot', methods=['POST'])
def webhook():
    if request.headers.get('content-type') == 'application/json':
        json_string = request.get_data().decode('utf-8')
        update = Update.de_json(json_string, bot_app.bot)
        asyncio.run(bot_app.process_update(update))
        return '', 200
    return 'Invalid', 403

@app.route('/ping')
def ping():
    return "Bot is alive!", 200

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
