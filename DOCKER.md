# FinCommerce Docker Deployment Guide 🚀

This project is fully containerized for seamless, cross-machine deployment. You can run the entire AI stack (Qdrant, Redis, FastAPI, and Next.js) with a single command.

## Quick Start

1. **Environment Config**: Ensure your `.env` file has your `GOOGLE_API_KEY`.
2. **Start the Stack**:
   ```bash
   docker-compose up -d
   ```
3. **Access the App**:
   - **Frontend**: http://localhost:3000
   - **Backend API**: http://localhost:8000/docs

---

## 📱 True Portability (Other Devices)

This setup is optimized for **cross-device access**. If you want to access the application from a phone, tablet, or another laptop on your WiFi network:

1. Find your computer's LAN IP address (e.g., `192.168.1.15`).
2. Open the browser on your mobile device.
3. Go to `http://192.168.1.15:3000`.
4. **Everything works!** The frontend automatically proxies requests to the backend via internal Docker networking. No configuration changes needed.

---

## 🛠️ Management Commands

### Stop and Clean Up
```bash
docker-compose down
```

### View Real-time Logs
```bash
docker logs -f fincommerce-backend
```

### Rebuild after major changes
```bash
docker-compose build --no-cache
docker-compose up -d
```

---

## 🧠 AI Model Persistence

- The first time you run the stack, the backend will download approximately **350MB** of AI models (CLIP ViT-B/32).
- We use a Docker volume called `model_cache` to store these models.
- **Benefit**: models are NOT redownloaded when you restart the containers.

## 📁 Data Storage

- **Qdrant**: Data is stored in `./data/qdrant_storage`.
- **Redis**: Data is stored in `./data/redis_data`.
- This ensures your product database and learning state survive container restarts.
