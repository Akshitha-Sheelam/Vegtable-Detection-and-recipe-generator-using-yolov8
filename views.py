import os.path

from django.shortcuts import render

from ultralytics import YOLO

import cv2
from PIL import Image
from django.conf import settings

import numpy as np

# Create your views here.
def index(request):
    return render(request, 'index.html')

def login(request):
    return render(request, 'Login.html')

def LogAction(request):
    username=request.POST['username']
    password=request.POST['password']
    if username=='Admin' and password=='Admin':
        return render(request, 'AdminHome.html')
    else:
        context={'msg':'Login Failed..!!'}
        return render(request, 'Login.html', context)

def home(request):
    return render(request, 'AdminHome.html')

global train,valid,test
def LoadDataset(request):
    global train, valid,test

    train="train/images"
    valid="valid/images"
    test = "test/images"

    context = {'msg': 'Dataset Loaded Successfully..!!'}
    return render(request, 'LoadDataset.html', context)

def SplitDataset(request):
    global train, valid,test
    # Example usage
    train = "train/images"
    test = "test/images"
    valid = "valid/images"

    # List all files in the folder and count them
    trian_len=sum(1 for f in os.listdir(train) if os.path.isfile(os.path.join(train, f)))
    valid_len = sum(1 for f in os.listdir(valid) if os.path.isfile(os.path.join(valid, f)))
    test_len = sum(1 for f in os.listdir(test) if os.path.isfile(os.path.join(test, f)))

    context={'msg':'Dataset Splited Training&Testing','training':"Training Images size: "+str(trian_len),'validation':"Validation Images Size: "+str(valid_len),'test':"Test Images Size: "+str(test_len)}
    return render(request, 'LoadDataset.html', context)

global model
def TrainYolo8(request):
    global train, validation, model
    if os.path.exists("Model/vegetable_model.pt"):

        model=YOLO("Model/vegetable_model.pt")
    else:
        dataset_yaml = 'data.yaml' #dataset configuration file
        model = YOLO('yolov8n.pt') #define yolo8n
        # Train the model
        model.train(data=dataset_yaml, epochs=50, imgsz=240)
        # Save the trained model
        model.save('Model/vegetable_model.pt')

    context = {'msg':'Vegetable Yolo Model Model Loaded Successfully From Model Folder'}
    return render(request,'ModelLoad.html', context)

def DetectVRecipe(request):
    return render(request, 'Upload.html')

# Function to generate a recipe based on detected vegetables
def generate_recipe(detected_classes):
    recipes = {
        "Bean": "Stir-fry beans with garlic and soy sauce for a quick and healthy dish.",
        "Bitter_Gourd": "Cook bitter gourd with onions and tomatoes for a traditional curry.",
        "Bottle_Gourd": "Prepare bottle gourd soup with spices for a comforting meal.",
        "Brinjal": "Make brinjal bharta with roasted eggplant and spices.",
        "Carrot": "Create a carrot salad with lemon juice and fresh herbs.",
        "Potato": "Bake potatoes with rosemary and olive oil for a classic side dish.",
        "Tomato": "Whip up a quick tomato soup with basil and cream."
    }
    recipe_texts = [recipes[cls] for cls in detected_classes if cls in recipes]
    return recipe_texts




def UploadAction(request):
    if request.method=='POST':
        # Assuming test_image is an uploaded file from a form
        test_image = request.FILES['image']
        image = Image.open(test_image)
        save_folder = os.path.join(settings.BASE_DIR, 'testing')
        image_name = test_image.name  # Keep the original file name
        save_path = os.path.join(save_folder, image_name)
        image.save(save_path)

        test_image="testing/"+image_name

        model = YOLO("Model/vegetable_model.pt")
        results = model(test_image, conf=0.3)#conf means confidence score of detection

        img =cv2.imread(test_image)
        if img is None:
            raise FileNotFoundError(f"Could not read the image at {test_image}")

        detected_classes = set()

        for result in results:
            for box in  result.boxes:
                cls_id = int(box.cls.item())
                cls_name = model.names[cls_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())  # Bounding box coordinates
                confidence = float(box.conf.item())
                # Add detected class to the set
                detected_classes.add(cls_name)

                # Draw bounding box and label
                label = f"{cls_name} ({confidence:.2f})"
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Green box
                cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        output_path="output/Detected_Image.jpg"
        cv2.imwrite(output_path, img)
        image = cv2.imread(output_path)
        resized_image = cv2.resize(image, (600, 600))
        cv2.imshow("Output Image", resized_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


        print(f"Output image saved to {output_path}")

        # Generate and print recipes for detected vegetables
        if detected_classes:

            print("\nDetected Vegetables:")
            for cls in detected_classes:
                print(f"- {cls}")
            #print("\nRecipes:")
            print(detected_classes)

            reci=generate_recipe(detected_classes)
            context={'Vegetables':detected_classes,'recipe':reci}
            return render(request,'Result.html',context)
        else:
            context = {'Vegetables': 'No Vegetable Detected..'}
            return render(request, 'Result.html', context)
