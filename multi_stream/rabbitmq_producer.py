import asyncio
import aio_pika
import json
import threading


class AsyncRabbitMQProducer:
    def __init__(self, host="localhost", queue_name="stream_stats", port=5673):

        self.host = host
        self.port = port
        self.queue_name = queue_name

        # Create a private event loop in a separate thread
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._start_loop, daemon=True)
        self.thread.start()

        # Start async initialization inside the event loop
        asyncio.run_coroutine_threadsafe(self._async_init(), self.loop)

    def _start_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    async def _async_init(self):
        self.connection = await aio_pika.connect_robust(host=self.host, port=self.port)
        self.channel = await self.connection.channel()
        await self.channel.declare_queue(self.queue_name, durable=True)

    async def _publish_async(self, message):
        await self.channel.default_exchange.publish(
            aio_pika.Message(
                body=json.dumps(message).encode(),
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
            ),
            routing_key=self.queue_name,
        )

    def publish(self, message):
        """Safe to call from any thread, any sync code"""
        asyncio.run_coroutine_threadsafe(self._publish_async(message), self.loop)

    def close(self):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
