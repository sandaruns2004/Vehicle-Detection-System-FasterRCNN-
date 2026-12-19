import unittest
from metrics import coco_metrics, operating_point, box_iou_xywh

def dataset(annotations):
    return {"info": {}, "images": [{"id": 1, "width": 100, "height": 100},
                                  {"id": 2, "width": 100, "height": 100}],
            "categories": [{"id": 0, "name": "group"},
                           {"id": 1, "name": "car"}, {"id": 2, "name": "bus"}],
            "annotations": [dict(id=i+1, image_id=im, category_id=cat,
                                 bbox=box, area=box[2]*box[3], iscrowd=0)
                            for i,(im,cat,box) in enumerate(annotations)]}

def prediction(im=1, cat=1, box=None, score=0.9):
    return {"image_id": im, "category_id": cat, "bbox": box or [0,0,10,10],
            "score": score}

class EvaluationTests(unittest.TestCase):
    def test_perfect_and_absent_class(self):
        data = dataset([(1,1,[0,0,10,10])])
        result = coco_metrics(data, [prediction()])
        self.assertAlmostEqual(result["coco"]["map"], 1.0)
        self.assertIsNone(result["per_class"][1]["map"])
        self.assertEqual(result["per_class"][1]["support"], 0)

    def test_duplicate_cannot_match_twice(self):
        data = dataset([(1,1,[0,0,10,10]), (1,1,[30,0,10,10])])
        preds = [prediction(score=0.99), prediction(score=0.98),
                 prediction(box=[30,0,10,10],score=0.97)]
        point = operating_point(data,preds)
        self.assertEqual((point["tp"],point["fp"],point["fn"]), (2,1,0))
        self.assertLess(coco_metrics(data,preds)["coco"]["map"], 1.0)

    def test_empty_image_predictions_are_false_positives(self):
        data = dataset([(1,1,[0,0,10,10])])
        preds = [prediction(im=2,score=0.99), prediction(score=0.9)]
        point = operating_point(data,preds)
        self.assertEqual((point["tp"],point["fp"]), (1,1))
        self.assertAlmostEqual(coco_metrics(data,preds)["coco"]["map"], 0.5)

    def test_same_class_match_even_if_other_class_overlaps_more(self):
        data = dataset([(1,1,[0,0,10,10]),(1,2,[1,0,10,10])])
        point = operating_point(data,[prediction(box=[1,0,10,10])])
        self.assertEqual((point["tp"],point["fp"],point["fn"]), (1,0,1))

    def test_wrong_class_and_unsupported_label(self):
        data = dataset([(1,1,[0,0,10,10])])
        point = operating_point(data,[prediction(cat=2),prediction(cat=13)])
        self.assertEqual((point["tp"],point["fp"],point["fn"]), (0,2,1))
        self.assertEqual(point["per_class"]["13"]["fp"], 1)

    def test_no_predictions(self):
        data = dataset([(1,1,[0,0,10,10])])
        self.assertEqual(operating_point(data,[])["fn"],1)
        self.assertAlmostEqual(coco_metrics(data,[])["coco"]["map"],0.0)

    def test_confidence_boundary_and_box_geometry(self):
        data = dataset([(1,1,[0,0,10,10])])
        self.assertEqual(operating_point(data,[prediction(score=0.5)],0.5)["tp"],1)
        self.assertEqual(operating_point(data,[prediction(score=0.49)],0.5)["fn"],1)
        self.assertAlmostEqual(box_iou_xywh([0,0,10,10],[[0,0,10,10]])[0],1.0)

if __name__ == "__main__":
    unittest.main()
