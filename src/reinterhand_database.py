import abc

from images_framework.categories import Category
from images_framework.regression.alignment.landmarks import HandLandmarkPart
from images_framework.datasets import Database

class ReInterHand(Database):
    def __init__(self):
        super().__init__()
        self._names = ['reinterhand']
        self._landmarks = {
            HandLandmarkPart.RWRIST : (0, ),
            HandLandmarkPart.RTHUMB : (1, 2, 3, 4),
            HandLandmarkPart.RINDEX : (5, 6, 7, 8),
            HandLandmarkPart.RMIDDLE : (9, 10, 11, 12),
            HandLandmarkPart.RRING : (13, 14, 15, 16),
            HandLandmarkPart.RPINKY : (17, 18, 19, 20),

            HandLandmarkPart.LWRIST : (21, ),
            HandLandmarkPart.LTHUMB : (22, 23, 24, 25),
            HandLandmarkPart.LINDEX : (26, 27, 28, 29),
            HandLandmarkPart.LMIDDLE : (30, 31, 32, 33),
            HandLandmarkPart.LRING : (34, 35, 36, 37),
            HandLandmarkPart.LPINKY : (38, 39, 40, 41)
        }
        self._categories = {0: Category.PERSON}
        self._colors = [(0, 255, 0)] # RGB => Verde
