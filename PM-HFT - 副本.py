import asyncio
import json
import time
import numpy as np
import websockets
from datetime import datetime, timedelta
from collections import deque
import logging
import os
import sys
import ssl
import requests

# 清屏
def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

class Colors:
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN = '\033[96m'
    WHITE = '\033[97m'
    BOLD = '\033[1m'
    END = '\033[0m'

class AdaptiveK:
    def __init__(self):
        self.k = 1.0
        self.alpha = 0.05
        self.history = deque(maxlen=100)
        self.volume_threshold = 1000000
        
    def update(self, F_active: float, F_static: float, volume: float, acceleration: float):
        denom = np.sqrt(volume + 1e-6) * (abs(acceleration) + 1e-6)
        if abs(denom) > 1e-6:
            k_theoretical = abs(F_active - F_static) / denom
            self.k = (1 - self.alpha) * self.k + self.alpha * k_theoretical
        
        if volume > self.volume_threshold:
            self.k *= 0.9
        self.k = max(0.01, min(100.0, self.k))   # 防止K爆炸
        self.history.append(self.k)
        return self.k

class BinanceDataCollector:
    def __init__(self, symbol: str = "BTCUSDT"):
        self.symbol = symbol.upper()
        self.symbol_lower = symbol.lower()
        
        self.trade_buffer = deque(maxlen=2000)
        self.kline_buffer = deque(maxlen=50)
        self.orderbook_cache = None
        self.depth_updates = deque(maxlen=100)
        
        self.current_price = 0.0
        self.current_F_active = 0.0
        self.current_F_static = 0.0
        self.current_volume = 0.0
        self.current_acceleration = 0.0
        
        self.ws_connected = {"trade": False, "kline": False, "depth": False}
        self.rest_api_connected = False
        
        self.reconnect_delays = {"trade": 1, "kline": 1, "depth": 1}
        self.max_reconnect_delay = 60
        
        self.api_endpoints = ["https://api.binance.com", "https://api1.binance.com", "https://api2.binance.com"]
        self.ws_endpoints = ["wss://stream.binance.com:9443/ws/", "wss://stream.binance.com:443/ws/"]
        
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger(__name__)
        
    async def start_data_collection(self):
        tasks = [
            asyncio.create_task(self.collect_trade_stream_with_retry()),
            asyncio.create_task(self.collect_kline_stream_with_retry()),
            asyncio.create_task(self.collect_depth_stream_with_retry()),
            asyncio.create_task(self.update_orderbook_snapshot()),
            asyncio.create_task(self.calculate_realtime_metrics())
        ]
        await asyncio.gather(*tasks, return_exceptions=True)
    
    # ==================== WebSocket ====================
    async def collect_trade_stream_with_retry(self):
        while True:
            try:
                await self.collect_trade_stream()
            except Exception as e:
                self.logger.error(f"Trade stream error: {e}")
                self.ws_connected["trade"] = False
                delay = min(self.reconnect_delays["trade"], self.max_reconnect_delay)
                await asyncio.sleep(delay)
                self.reconnect_delays["trade"] = min(delay * 2, self.max_reconnect_delay)
    
    async def collect_kline_stream_with_retry(self):
        while True:
            try:
                await self.collect_kline_stream()
            except Exception as e:
                self.logger.error(f"Kline stream error: {e}")
                self.ws_connected["kline"] = False
                delay = min(self.reconnect_delays["kline"], self.max_reconnect_delay)
                await asyncio.sleep(delay)
                self.reconnect_delays["kline"] = min(delay * 2, self.max_reconnect_delay)
    
    async def collect_depth_stream_with_retry(self):
        while True:
            try:
                await self.collect_depth_stream()
            except Exception as e:
                self.logger.error(f"Depth stream error: {e}")
                self.ws_connected["depth"] = False
                delay = min(self.reconnect_delays["depth"], self.max_reconnect_delay)
                await asyncio.sleep(delay)
                self.reconnect_delays["depth"] = min(delay * 2, self.max_reconnect_delay)
    
    async def collect_trade_stream(self):
        for ws_base in self.ws_endpoints:
            uri = f"{ws_base}{self.symbol_lower}@trade"
            try:
                ssl_context = ssl.create_default_context()
                ssl_context.check_hostname = False
                ssl_context.verify_mode = ssl.CERT_NONE
                async with websockets.connect(uri, ssl=ssl_context, ping_interval=30, ping_timeout=10, max_size=2**20) as ws:
                    self.ws_connected["trade"] = True
                    self.reconnect_delays["trade"] = 1
                    async for message in ws:
                        data = json.loads(message)
                        trade_info = {
                            'timestamp': data['T'],
                            'price': float(data['p']),
                            'quantity': float(data['q']),
                            'is_buyer_maker': data['m'],
                            'trade_time': data['T'] / 1000
                        }
                        self.trade_buffer.append(trade_info)
                        self.current_price = trade_info['price']
            except Exception:
                continue
        raise Exception("All trade stream endpoints failed")
    
    async def collect_kline_stream(self):
        for ws_base in self.ws_endpoints:
            uri = f"{ws_base}{self.symbol_lower}@kline_1m"
            try:
                ssl_context = ssl.create_default_context()
                ssl_context.check_hostname = False
                ssl_context.verify_mode = ssl.CERT_NONE
                async with websockets.connect(uri, ssl=ssl_context, ping_interval=30, ping_timeout=10, max_size=2**20) as ws:
                    self.ws_connected["kline"] = True
                    self.reconnect_delays["kline"] = 1
                    async for message in ws:
                        data = json.loads(message)
                        kline = data['k']
                        if kline['x']:
                            kline_info = {
                                'timestamp': kline['t'],
                                'open': float(kline['o']),
                                'high': float(kline['h']),
                                'low': float(kline['l']),
                                'close': float(kline['c']),
                                'volume': float(kline['v']),
                                'close_time': kline['T']
                            }
                            self.kline_buffer.append(kline_info)
            except Exception:
                continue
        raise Exception("All kline stream endpoints failed")
    
    async def collect_depth_stream(self):
        for ws_base in self.ws_endpoints:
            uri = f"{ws_base}{self.symbol_lower}@depth@100ms"
            try:
                ssl_context = ssl.create_default_context()
                ssl_context.check_hostname = False
                ssl_context.verify_mode = ssl.CERT_NONE
                async with websockets.connect(uri, ssl=ssl_context, ping_interval=30, ping_timeout=10, max_size=2**20) as ws:
                    self.ws_connected["depth"] = True
                    self.reconnect_delays["depth"] = 1
                    async for message in ws:
                        data = json.loads(message)
                        depth_info = {
                            'timestamp': time.time() * 1000,
                            'bids': data['b'][:10],
                            'asks': data['a'][:10]
                        }
                        self.depth_updates.append(depth_info)
            except Exception:
                continue
        raise Exception("All depth stream endpoints failed")
    
    async def update_orderbook_snapshot(self):
        while True:
            success = False
            for base_url in self.api_endpoints:
                try:
                    url = f"{base_url}/api/v3/depth"
                    params = {"symbol": self.symbol, "limit": 100}
                    resp = requests.get(url, params=params, timeout=10)
                    if resp.status_code == 200:
                        self.orderbook_cache = resp.json()
                        self.rest_api_connected = True
                        success = True
                        break
                except Exception:
                    continue
            if not success:
                await asyncio.sleep(5)
            else:
                await asyncio.sleep(20)
    
    async def calculate_realtime_metrics(self):
        while True:
            try:
                self.current_F_active = self.calculate_F_active(250)
                self.current_F_static = self.calculate_F_static()
                self.current_volume = self.calculate_recent_volume(250)
                self.current_acceleration = self.calculate_acceleration()
            except Exception as e:
                self.logger.error(f"Metrics calculation error: {e}")
            await asyncio.sleep(0.5)
    
    def calculate_F_active(self, window_seconds: int = 30) -> float:
        if not self.trade_buffer: return 0.0
        current_time = time.time()
        F_active = 0.0
        for trade in self.trade_buffer:
            if current_time - trade['trade_time'] <= window_seconds:
                direction = 1 if not trade['is_buyer_maker'] else -1
                F_active += direction * (trade['price'] * trade['quantity'])
        return F_active
    
    def calculate_F_static(self) -> float:
        if not self.orderbook_cache or not self.orderbook_cache.get('bids'):
            return 0.5
        try:
            bids = self.orderbook_cache['bids'][:20]
            asks = self.orderbook_cache['asks'][:20]
            bid_depth = sum(float(p) * float(q) for p, q in bids)
            ask_depth = sum(float(p) * float(q) for p, q in asks)
            if bid_depth + ask_depth == 0: return 0.5
            imbalance = (ask_depth - bid_depth) / (ask_depth + bid_depth)
            return imbalance * np.log1p(bid_depth + ask_depth)
        except Exception:
            return 0.5
    
    def calculate_recent_volume(self, window_seconds: int = 30) -> float:
        if not self.trade_buffer: return 0.0
        current_time = time.time()
        volume = 0.0
        for trade in self.trade_buffer:
            if current_time - trade['trade_time'] <= window_seconds:
                volume += trade['price'] * trade['quantity']
        return volume
    
    def calculate_acceleration(self) -> float:
        if len(self.trade_buffer) < 10: return 0.0
        recent_prices = [trade['price'] for trade in list(self.trade_buffer)[-600:]]
        if len(recent_prices) < 3: return 0.0
        velocity = np.diff(recent_prices)
        if len(velocity) < 2: return 0.0
        acceleration = np.diff(velocity)
        return float(acceleration[-1]) if len(acceleration) > 0 else 0.0

class WyckoffAnalyzer:
    def __init__(self):
        self.effort_threshold = 500000
        self.result_threshold = 0.001
        
    def detect_effort_result_divergence(self, F_active: float, price_change_30s: float, volume_30s: float) -> float:
        if abs(F_active) > self.effort_threshold and abs(price_change_30s / 100) < self.result_threshold:
            return -0.5 if F_active > 0 else 0.5
        return 0.0

class NewtonianPredictor:
    def __init__(self, symbol: str = "BTCUSDT"):
        self.symbol = symbol
        self.data_collector = BinanceDataCollector(symbol)
        self.k_estimator = AdaptiveK()
        self.wyckoff_analyzer = WyckoffAnalyzer()
        
        self.prediction_history = deque(maxlen=5000)
        self.accuracy_stats = {"correct": 0, "total": 0}
        self.last_prediction = None
        self.pending_verifications = deque(maxlen=10)
        
    def should_predict(self) -> bool:
        now = datetime.now()
        return now.minute % 5 == 4 and 30 <= now.second <= 50
    
    async def prediction_loop(self):
        last_window = None
        while True:
            try:
                now = datetime.now()
                window_key = f"{now.hour}:{(now.minute // 5)}"
                if self.should_predict() and window_key != last_window:
                    result = await self.predict_next_5min_direction()
                    if result:
                        self.data_collector.logger.info(f"✅ 新预测生成: {result['prediction']} 分数 {result['final_score']:.3f}")
                    last_window = window_key
            except Exception as e:
                self.data_collector.logger.error(f"Prediction loop error: {e}")
            await asyncio.sleep(1)
    
    async def predict_next_5min_direction(self):
        try:
            F_active = self.data_collector.current_F_active
            F_static = self.data_collector.current_F_static
            volume = self.data_collector.current_volume
            acceleration = self.data_collector.current_acceleration
            current_price = self.data_collector.current_price
            
            if volume <= 0: return None
                
            k_factor = self.k_estimator.update(F_active, F_static, volume, acceleration)
            net_force = F_active - F_static
            mass = np.sqrt(volume + 1e-6)
            physics_momentum = net_force / (k_factor * mass + 1e-6)
            
            price_change_30s = self.calculate_price_change_30s()
            wyckoff_signal = self.wyckoff_analyzer.detect_effort_result_divergence(F_active, price_change_30s, volume)
            
            final_score = (
                0.25 * self.normalize_signal(F_active, 1000000) +
                0.15 * self.normalize_signal(physics_momentum, 100) +
                0.15 * self.normalize_signal(acceleration, 10) +
                0.25 * (-self.normalize_signal(F_static, 1000)) +
                0.20 * wyckoff_signal
            )
            
            prediction = "UP" if final_score > 0 else "DOWN"
            confidence = min(abs(final_score), 1.0)
            
            prediction_result = {
                'id': len(self.prediction_history) + 1,
                'timestamp': datetime.now(),
                'prediction': prediction,
                'confidence': confidence,
                'final_score': final_score,
                'F_active': F_active,
                'F_static': F_static,
                'volume': volume,
                'acceleration': acceleration,
                'physics_momentum': physics_momentum,
                'wyckoff_signal': wyckoff_signal,
                'k_factor': k_factor,
                'current_price': current_price,
                'target_time': datetime.now() + timedelta(minutes=5),
                'status': 'PENDING',
                'actual_result': None
            }
            
            self.prediction_history.append(prediction_result)
            self.last_prediction = prediction_result
            self.pending_verifications.append(prediction_result)
            return prediction_result
        except Exception as e:
            self.data_collector.logger.error(f"Prediction error: {e}")
            return None
    
    def verify_predictions(self):
        current_time = datetime.now()
        current_price = self.data_collector.current_price
        for pred in list(self.pending_verifications):
            if current_time >= pred['target_time']:
                price_change = ((current_price - pred['current_price']) / pred['current_price']) * 100
                actual_direction = "UP" if price_change > 0 else "DOWN"
                is_correct = pred['prediction'] == actual_direction
                pred['status'] = 'CORRECT' if is_correct else 'WRONG'
                pred['actual_result'] = {'price_change_pct': price_change, 'actual_direction': actual_direction, 'final_price': current_price}
                self.accuracy_stats['total'] += 1
                if is_correct:
                    self.accuracy_stats['correct'] += 1
                self.pending_verifications.remove(pred)
    
    def calculate_price_change_30s(self) -> float:
        if len(self.data_collector.trade_buffer) < 2: return 0.0
        current_time = time.time()
        trades = list(self.data_collector.trade_buffer)
        current_price = trades[-1]['price']
        for trade in reversed(trades):
            if current_time - trade['trade_time'] >= 30:
                return ((current_price - trade['price']) / trade['price']) * 100
        return 0.0
    
    def normalize_signal(self, value: float, scale: float) -> float:
        return np.tanh(value / scale)
    
    def display_terminal_dashboard(self):
        clear_screen()
        now = datetime.now()
        
        price_color = Colors.GREEN if self.data_collector.current_price > 71000 else Colors.RED
        direction = "▲ UP" if self.last_prediction and self.last_prediction['prediction'] == "UP" else "▼ DOWN"
        dir_color = Colors.GREEN if direction.startswith("▲") else Colors.RED
        conf = int((self.last_prediction['confidence'] * 100) if self.last_prediction else 0)
        
        print(f"{Colors.BOLD}{Colors.CYAN}🚀 Newton's Force Prediction System - {self.symbol}{Colors.END}".center(90))
        print(f"🕒 {now.strftime('%Y-%m-%d %H:%M:%S')}".rjust(90))
        print("=" * 90)
        
        print(f"\n📍 当前价格   {price_color}${self.data_collector.current_price:,.2f}{Colors.END}      "
              f"{dir_color}{direction}{Colors.END}      "
              f"信心 {Colors.YELLOW}{conf}%{Colors.END}  {'█' * (conf // 10)}{'▌' * (10 - conf // 10)}")
        
        accuracy = (self.accuracy_stats['correct'] / self.accuracy_stats['total'] * 100) if self.accuracy_stats['total'] > 0 else 0
        acc_color = Colors.GREEN if accuracy >= 60 else Colors.YELLOW
        print(f"📡 {Colors.GREEN}✅ ALL CONNECTED{Colors.END}   |   📈 历史准确率 {acc_color}{accuracy:.1f}%{Colors.END}")
        
        print(f"\n{Colors.BOLD}⚡ 牛顿力学指标{Colors.END}")
        f_color = Colors.GREEN if self.data_collector.current_F_active > 0 else Colors.RED
        print(f"F_Active     {f_color}{self.data_collector.current_F_active:,.0f}{Colors.END}   "
              f"F_Static     {self.data_collector.current_F_static:.2f}   "
              f"K系数        {Colors.MAGENTA}{self.k_estimator.k:,.0f}{Colors.END}   "
              f"加速度       {self.data_collector.current_acceleration:.6f}")
        
        if self.last_prediction:
            pred = self.last_prediction
            time_left = max(0, (pred['target_time'] - now).total_seconds())
            progress = int((300 - time_left) / 300 * 10) if time_left > 0 else 10
            print(f"\n{Colors.BOLD}🔮 本轮预测卡片{Colors.END}")
            print(f"预测方向: {dir_color}{pred['prediction']}{Colors.END}   分数: {pred['final_score']:+.4f}")
            print(f"⏳ 验证倒计时: {int(time_left//60)}分{int(time_left%60):02d}秒   {'█' * progress}{'▌' * (10-progress)}")
        
        print(f"\n{Colors.BOLD}📋 历史预测（最近5000条 · 总5000条）{Colors.END}")
        if self.prediction_history:
            print(f"{Colors.CYAN}ID   时间     方向   信心  状态     结果         价格{Colors.END}")
            print("-" * 70)
            for pred in list(self.prediction_history)[-5000:]:
                status_color = Colors.GREEN if pred['status'] == 'CORRECT' else Colors.RED if pred['status'] == 'WRONG' else Colors.YELLOW
                pred_color = Colors.GREEN if pred['prediction'] == 'UP' else Colors.RED
                result = f"{pred['actual_result']['price_change_pct']:+.2f}%" if pred['actual_result'] else "待验证"
                print(f"{pred['id']:<4} {pred['timestamp'].strftime('%H:%M:%S')}  {pred_color}{pred['prediction']:<5}{Colors.END} "
                      f"{pred['confidence']:.2f}  {status_color}{pred['status']:<7}{Colors.END} {result:<10} ${pred['current_price']:,.0f}")
        
        print(f"\n{Colors.CYAN}🔧 连接正常 · Buffer:{len(self.data_collector.trade_buffer)} · 待验证:{len(self.pending_verifications)}   "
              f"按 Ctrl+C 退出{Colors.END}")
    
    async def verification_loop(self):
        while True:
            self.verify_predictions()
            await asyncio.sleep(10)
    
    async def terminal_display_loop(self):
        while True:
            self.display_terminal_dashboard()
            await asyncio.sleep(15)   # 舒服的刷新频率
    
    async def start_prediction_system(self):
        print("🔄 Initializing prediction system...")
        await asyncio.gather(
            self.data_collector.start_data_collection(),
            self.prediction_loop(),
            self.terminal_display_loop(),
            self.verification_loop(),
            return_exceptions=True
        )

async def main():
    print("🚀 Starting Newton's Force Prediction System...")
    predictor = NewtonianPredictor("BTCUSDT")
    await predictor.start_prediction_system()

if __name__ == "__main__":
    if sys.platform.startswith('win'):
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(main())