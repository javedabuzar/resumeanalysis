# ==============================================================================
# deploy-lambda.ps1  —  AI Resume Analyzer: ECR + Lambda Container Deployment
# Usage:  .\deploy-lambda.ps1
# Prereqs: AWS CLI configured (aws configure), Docker Desktop running
# ==============================================================================

# ── EDIT THESE FOUR VARIABLES ────────────────────────────────────────────────
$AWS_ACCOUNT_ID  = "YOUR_ACCOUNT_ID"       # e.g. 123456789012
$AWS_REGION      = "us-east-1"             # e.g. us-east-1
$FUNCTION_NAME   = "resume-analyzer"       # Lambda function name
$ECR_REPO        = "resume-analyzer"       # ECR repository name
# ─────────────────────────────────────────────────────────────────────────────

$IMAGE_URI = "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/${ECR_REPO}:latest"

Write-Host "`n=== Step 1: Create ECR repository (skips if already exists) ===" -ForegroundColor Cyan
aws ecr describe-repositories --repository-names $ECR_REPO --region $AWS_REGION 2>$null
if ($LASTEXITCODE -ne 0) {
    aws ecr create-repository --repository-name $ECR_REPO --region $AWS_REGION
    Write-Host "ECR repository created." -ForegroundColor Green
} else {
    Write-Host "ECR repository already exists." -ForegroundColor Yellow
}

Write-Host "`n=== Step 2: Authenticate Docker to ECR ===" -ForegroundColor Cyan
aws ecr get-login-password --region $AWS_REGION |
    docker login --username AWS --password-stdin "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"
if ($LASTEXITCODE -ne 0) { Write-Error "Docker ECR login failed."; exit 1 }

Write-Host "`n=== Step 3: Build Lambda container image ===" -ForegroundColor Cyan
docker build -f Dockerfile.lambda -t "${ECR_REPO}:latest" .
if ($LASTEXITCODE -ne 0) { Write-Error "Docker build failed."; exit 1 }

Write-Host "`n=== Step 4: Tag and push image to ECR ===" -ForegroundColor Cyan
docker tag "${ECR_REPO}:latest" $IMAGE_URI
docker push $IMAGE_URI
if ($LASTEXITCODE -ne 0) { Write-Error "Docker push failed."; exit 1 }
Write-Host "Image pushed: $IMAGE_URI" -ForegroundColor Green

Write-Host "`n=== Step 5: Deploy / Update Lambda function ===" -ForegroundColor Cyan
# Check if function already exists
aws lambda get-function --function-name $FUNCTION_NAME --region $AWS_REGION 2>$null
if ($LASTEXITCODE -eq 0) {
    # Update existing function's container image
    Write-Host "Updating existing Lambda function..." -ForegroundColor Yellow
    aws lambda update-function-code `
        --function-name $FUNCTION_NAME `
        --image-uri $IMAGE_URI `
        --region $AWS_REGION
} else {
    # Create new Lambda function from container image
    Write-Host "Creating new Lambda function..." -ForegroundColor Yellow

    # You need an IAM execution role — create one in the console first or paste ARN here
    $ROLE_ARN = "arn:aws:iam::${AWS_ACCOUNT_ID}:role/lambda-execution-role"

    aws lambda create-function `
        --function-name $FUNCTION_NAME `
        --package-type Image `
        --code ImageUri=$IMAGE_URI `
        --role $ROLE_ARN `
        --timeout 30 `
        --memory-size 512 `
        --environment "Variables={API_KEY=change-me-in-console}" `
        --region $AWS_REGION
}

if ($LASTEXITCODE -ne 0) { Write-Error "Lambda deploy failed."; exit 1 }

Write-Host "`n=== Step 6: Wait for update to complete ===" -ForegroundColor Cyan
aws lambda wait function-updated --function-name $FUNCTION_NAME --region $AWS_REGION
Write-Host "Lambda function is live!" -ForegroundColor Green

Write-Host "`n=== Step 7: Get function URL (if configured) ===" -ForegroundColor Cyan
aws lambda get-function-url-config --function-name $FUNCTION_NAME --region $AWS_REGION 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "No function URL set. Add API Gateway in the AWS Console, or run:" -ForegroundColor Yellow
    Write-Host "  aws lambda create-function-url-config --function-name $FUNCTION_NAME --auth-type NONE --region $AWS_REGION" -ForegroundColor Gray
}

Write-Host "`n✅ Deployment complete!" -ForegroundColor Green
Write-Host "Image URI : $IMAGE_URI"
Write-Host "Function  : $FUNCTION_NAME ($AWS_REGION)"
