# AWS Production Deployment Guide: AI Resume Analyzer

This document outlines the step-by-step production deployment process, system architecture, security configurations, and operational best practices for the AI Resume Analyzer SaaS API.

---

## 🏗️ System Architecture & Data Flow

```
   ┌─────────────────────────────────────────────────────────────┐
   │                       AWS Cloud (VPC)                       │
   │                                                             │
   │   ┌───────────────┐       ┌───────────────┐                 │
   │   │  AWS S3       │       │AWS CloudWatch │                 │
   │   │  - Resumes    │       │- Log Groups   │                 │
   │   │  - Model PKLs │       │- Metrics      │                 │
   │   └───────▲───────┘       └───────▲───────┘                 │
   │           │                       │                         │
   │           │ IAM Read/Write        │ Forward Logs            │
   │           │                       │                         │
   │   ┌───────┴───────────────────────┴───────┐                 │
   │   │             AWS EC2 Instance          │                 │
   │   │  - Nginx (Reverse Proxy + SSL)        │                 │
   │   │  - Gunicorn/Uvicorn (FastAPI)         │                 │
   │   │  - Local Caching & Memory Model       │                 │
   │   └───────▲───────────────────────────────┘                 │
   │           │                                                 │
   │           │ Private HTTP Integration                        │
   │           │                                                 │
   │   ┌───────┴───────────────────────────────┐                 │
   │   │           AWS API Gateway             │                 │
   │   │  - Throttling & Usage Plans           │                 │
   │   │  - Authentication Proxy               │                 │
   │   └───────▲───────────────────────────────┘                 │
   └───────────┼─────────────────────────────────────────────────┘
               │
               │ HTTPS Requests
               │
        [ HR Clients / SaaS Users ]
```

### Flow Walkthrough
1. **Request Intake**: Client applications send HTTPS requests containing resume text/files and job descriptions to **AWS API Gateway**.
2. **API Gatekeeping**: API Gateway validates the request, checks headers (JWT or API Key), performs rate-limiting/throttling, and forwards it to the private IP of the **EC2 Instance**.
3. **Application Layer**: **Nginx** handles SSL termination, acting as a reverse proxy, and passes request headers/bodies to **Gunicorn/Uvicorn** worker processes running the **FastAPI Application**.
4. **Parsing & Inference**: 
   - PDF/DOCX resumes are parsed into plain text in-memory.
   - Text is run through the NLP Preprocessor.
   - The pre-loaded TF-IDF Vectorizer and ML Model perform role prediction.
   - The ATS Engine performs Cosine Similarity scoring and skill extraction.
5. **Observability & Backup**:
   - Resumes and processing metadata are archived to **S3** for auditing and future model retraining.
   - System and application logs are streamed to **AWS CloudWatch** via the unified CloudWatch Agent.
6. **Response Delivery**: The client receives a structured JSON response under `<2 seconds` (cached inquiries take `<10 milliseconds`).

---

## ☁️ Step-by-Step AWS EC2 Deployment

### 1. Launching the EC2 Instance
1. Log into your **AWS Console** and navigate to **EC2**.
2. Click **Launch Instance** and configure:
   - **Name**: `ai-resume-saas-api`
   - **AMI**: Ubuntu Server 22.04 LTS (HVM), SSD Volume Type.
   - **Instance Type**: `t3.medium` (2 vCPUs, 4 GiB RAM) or `c6i.large` (2 vCPUs, 4 GiB RAM, compute-optimized for ML inference).
   - **Key Pair**: Create or select an existing `.pem` key pair for SSH access.
3. **Network Settings**:
   - Create a security group allowing:
     - Inbound port `22` (SSH) - Restricted to your administrative IP.
     - Inbound port `80` (HTTP) - Open to public (redirected to HTTPS).
     - Inbound port `443` (HTTPS) - Open to public (handled by Nginx).

### 2. S3 Bucket & IAM Instance Profile Setup
To secure model storage without exposing AWS keys in `.env` files:
1. Go to **IAM Console** > **Roles** > **Create Role**.
2. Select **AWS Service** and choose **EC2**.
3. Attach policies:
   - Create a custom policy named `S3ResumeAccessPolicy` allowing `s3:GetObject` and `s3:PutObject` on your bucket:
     ```json
     {
         "Version": "2012-10-17",
         "Statement": [
             {
                 "Effect": "Allow",
                 "Action": [
                     "s3:GetObject",
                     "s3:PutObject"
                 ],
                 "Resource": [
                     "arn:aws:s3:::ai-resume-saas-bucket/*",
                     "arn:aws:s3:::ai-resume-saas-bucket"
                 ]
             }
         ]
     }
     ```
4. Name the role `EC2-Resume-SaaS-Role` and save.
5. Go to **EC2 Console** > Select your Instance > **Actions** > **Security** > **Modify IAM Role** > Select `EC2-Resume-SaaS-Role` > Save.
6. Upload your trained `model.pkl` and `vectorizer.pkl` to `s3://ai-resume-saas-bucket/models/`.

### 3. Server Provisioning & Environment Setup
Connect to the server via SSH:
```bash
ssh -i /path/to/key.pem ubuntu@your-ec2-ip
```

Update system packages and install python/git/nginx:
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3-pip python3-venv python3-dev nginx git
```

Clone the repository and build the virtual environment:
```bash
cd /var/www
sudo git clone https://github.com/yourorg/ai-resume-analyzer.git
sudo chown -R ubuntu:ubuntu ai-resume-analyzer
cd ai-resume-analyzer

# Setup Virtual Environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create the `.env` file for production configuration:
```bash
cat <<EOT > .env
API_KEY=your-production-secret-api-key
JWT_SECRET=your-production-jwt-token-signing-key
S3_BUCKET_NAME=ai-resume-saas-bucket
AWS_REGION=us-east-1
EOT
```

Download model files from S3 at launch (optional script, otherwise loaded directly by application):
```bash
aws s3 cp s3://ai-resume-saas-bucket/models/model.pkl models/model.pkl
aws s3 cp s3://ai-resume-saas-bucket/models/vectorizer.pkl models/vectorizer.pkl
```

### 4. Running FastAPI with Gunicorn & Systemd
Create a systemd service file to manage the FastAPI process:
```bash
sudo nano /etc/systemd/system/fastapi.service
```

Paste the following configuration:
```ini
[Unit]
Description=FastAPI Gunicorn/Uvicorn Server for AI Resume SaaS
After=network.target

[Service]
User=ubuntu
WorkingDirectory=/var/www/ai-resume-analyzer
ExecStart=/var/www/ai-resume-analyzer/venv/bin/gunicorn -w 4 -k uvicorn.workers.UvicornWorker app.main:app --bind 127.0.0.1:8000 --timeout 120
Restart=always
Environment=PATH=/var/www/ai-resume-analyzer/venv/bin:/usr/bin:/bin
EnvironmentFile=/var/www/ai-resume-analyzer/.env

[Install]
WantedBy=multi-user.target
```

Enable and start the service:
```bash
sudo systemctl daemon-reload
sudo systemctl enable fastapi
sudo systemctl start fastapi
sudo systemctl status fastapi
```

### 5. Configuring Nginx as Reverse Proxy
Remove the default Nginx site configuration:
```bash
sudo rm /etc/nginx/sites-enabled/default
sudo nano /etc/nginx/sites-available/fastapi
```

Add the proxy configuration:
```nginx
server {
    listen 80;
    server_name api.yourcompany.com; # Replace with your domain

    client_max_body_size 10M; # Support large resume uploads

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

Link the configuration file and restart Nginx:
```bash
sudo ln -s /etc/nginx/sites-available/fastapi /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl restart nginx
```

Secure the server with Let's Encrypt SSL:
```bash
sudo apt install certbot python3-certbot-nginx -y
sudo certbot --nginx -d api.yourcompany.com
```

---

## ⚡ Production Observability & Logging

### AWS CloudWatch Integration
To collect logs from Nginx and our FastAPI application:
1. Install the CloudWatch Unified Agent:
   ```bash
   wget https://s3.amazonaws.com/amazoncloudwatch-agent/ubuntu/amd64/latest/amazon-cloudwatch-agent.deb
   sudo dpkg -i -E ./amazon-cloudwatch-agent.deb
   ```
2. Create the configuration file `/opt/aws/amazon-cloudwatch-agent/bin/config.json`:
   ```json
   {
       "agent": {
           "metrics_collection_interval": 60,
           "run_as_user": "cwagent"
       },
       "logs": {
           "logs_collected": {
               "files": {
                   "collect_list": [
                       {
                           "file_path": "/var/log/nginx/access.log",
                           "log_group_name": "ai-resume-nginx-access",
                           "log_stream_name": "{hostname}"
                       },
                       {
                           "file_path": "/var/log/syslog",
                           "log_group_name": "ai-resume-syslog",
                           "log_stream_name": "{hostname}"
                       }
                   ]
               }
           }
       }
   }
   ```
3. Start the agent:
   ```bash
   sudo /opt/aws/amazon-cloudwatch-agent/bin/amazon-cloudwatch-agent-ctl -a fetch-config -m ec2 -c file:/opt/aws/amazon-cloudwatch-agent/bin/config.json -s
   ```

---

## 🚀 Scaling & Optimization Strategies

### 1. High Availability (Horizontal Scaling)
For higher traffic, replace a single EC2 setup with a scalable tier:
- **Application Load Balancer (ALB)**: Acts as the entrypoint for API Gateway, routing traffic across multiple EC2 instances.
- **Auto Scaling Group (ASG)**: Automatically scales the number of EC2 instances based on CPU utilization or Request Count per Target metrics.
- **Shared Storage**: Pulls model configurations from S3 dynamically during instance bootstrap scripts (User Data).

### 2. Serverless Inference (AWS Lambda)
For an ultra-lightweight, zero-idle-cost option, compile the inference script into a Docker container and serve it via **AWS Lambda**:
- Package the FastAPI application, model artifacts, and preprocessors using a Docker base image (e.g., `public.ecr.aws/lambda/python:3.9`).
- Use **Mangum** to wrap the FastAPI application to run inside Lambda handler loops.
- Attach the Lambda function directly to **AWS API Gateway (HTTP API)**.
- *Pros*: Scalable, zero maintenance, cost-effective for irregular traffic.
- *Cons*: Cold starts (can take 3-5 seconds to load the 8,000-feature ML model). Mitigate this using **Provisioned Concurrency**.

### 3. Caching & Memory Footprint
- **LRU In-Memory Caching**: Implemented inside `app/main.py`. This avoids redundant tokenization, matching, and prediction steps for repetitive requests.
- **Redis Cache Layer**: In a multi-node cluster, replace local cache dictionaries with **AWS ElastiCache (Redis)**. This ensures all API workers across instances share a centralized cache, keeping end-to-end response times under <20ms for cached hits.
