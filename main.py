from src import id_varification

if __name__ == "__main__":
    img_path = "img\p12.jpg"
    id_path = "img\p13.jpg"

    print(id_varification.is_same_person(img_path, id_path))