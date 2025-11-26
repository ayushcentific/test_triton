import sys
import os
import tritonclient.grpc as grpcclient
from tritonclient.utils import InferenceServerException
import tritonclient.utils as utils
from typing import List, Dict, Tuple
import tritonclient.utils.shared_memory as shm
import threading
import numpy as np
import cv2


# Adding working directory to path to run the files as standalone
curr_wd = os.getcwd()
print(curr_wd)

if curr_wd not in sys.path:
    sys.path.append(curr_wd)  # add working directory to PATH


class TritonInferenceServer:
    """
    Deals in the performing shared memory inference requests with triton inference servers and get detections
    """

    @classmethod
    def load(cls, model_name, model_version, mem_region_id, input_byte_size, output_byte_size):
        """
        Creates grpc client for performing the inference
        Performs the health checks required
        Initiates the triton inference server once everything is fine
        """
        try:
            triton_client = grpcclient.InferenceServerClient(
                url="127.0.0.1:7001", verbose=False)  # earlier verbose=True
        except Exception as e:
            print("client creation failed: " + str(e))
            sys.exit(1)

        # Health check
        if not triton_client.is_server_live():
            print("FAILED : is_server_live")
            sys.exit(1)

        if not triton_client.is_server_ready():
            print("FAILED : is_server_ready")
            sys.exit(1)

        if not triton_client.is_model_ready(model_name):
            print("FAILED : is_model_ready")
            sys.exit(1)

        try:
            metadata = triton_client.get_model_metadata(model_name)
            print(metadata)
        except InferenceServerException as ex:
            if "Request for unknown model" not in ex.message():
                print("FAILED : get_model_metadata")
                print("Got: {}".format(ex.message()))
                sys.exit(1)
            else:
                print("FAILED : get_model_metadata")
                sys.exit(1)

        # Model configuration
        try:
            config = triton_client.get_model_config(model_name)
            if not (config.config.name == model_name):
                print("FAILED: get_model_config")
                sys.exit(1)
            print(config)
        except InferenceServerException as ex:
            print("FAILED : get_model_config")
            print("Got: {}".format(ex.message()))
            sys.exit(1)

        return cls(triton_client, model_name, model_version, mem_region_id, input_byte_size, output_byte_size)

    def __init__(self, triton_client, model_name, model_version, mem_region_id, input_byte_size, output_byte_size):
        """
        Creates and registers the shared memory handlers based on the memory region
        Perform triton inference using the shared memory handlers of both input and output
        """
        self.model_name = model_name
        self.model_version = model_version
        self.triton_client = triton_client
        self.mem_region_id = mem_region_id
        self.input_byte_size = input_byte_size
        self.output_byte_size = output_byte_size
        # unregistering the shared memory if present
        # self.unregister_shared_memory()
        # self.shm_op0_handle, self.shm_ip0_handle = self.create_and_register_memory_region()
        # self.inputs, self.outputs = self.get_inp_and_out_placeholders()
        self._thread_local = threading.local()
    def __call__(self, input_image_buffer):
        return self.infer(input_image_buffer)
    
    @staticmethod
    def iou(box1, box2) -> float:
        """Calculate Intersection over Union"""
        x1_1, y1_1, x2_1, y2_1 = box1[0], box1[1], box1[2], box1[3]
        x1_2, y1_2, x2_2, y2_2 = box2[0], box2[1], box2[2], box2[3]
        
        xi1 = max(x1_1, x1_2)
        yi1 = max(y1_1, y1_2)
        xi2 = min(x2_1, x2_2)
        yi2 = min(y2_1, y2_2)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0
    
    def non_max_suppression(self, detections, iou_threshold):
        """Apply Non-Maximum Suppression"""
        detections = sorted(detections, key=lambda x: x[4], reverse=True)
        keep = []
        while detections:
            current = detections.pop(0)
            keep.append(current)
            detections = [
                det for det in detections
                if self.iou(current, det) < iou_threshold
            ]
        
        return keep
    
    def preprocess(self, img):
        """Convert frame to model input format"""
        img = cv2.resize(img, (640, 640))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1))
        return np.expand_dims(img, axis=0)
    
    
    def postprocess(
        self,
        output: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        orig_shape: Tuple[int, int] = (640, 640),
        input_shape: Tuple[int, int] = (640, 640),
    ) -> List[np.ndarray]:
        """
        Fully vectorized YOLOv5 postprocessing for batched Triton output.
        Accepts output shape (B, 84, 8400).
        Returns detections per slice without Python loops.
        """
        if output.ndim == 2:  # (84, 8400)
            output = np.expand_dims(output, axis=0)

        B, C, N = output.shape  # (batch, channels, anchors)
        preds = np.transpose(output, (0, 2, 1))  # → (B, 8400, 84)

        xywh = preds[..., :4]              # (B, 8400, 4)
        class_scores = preds[..., 4:]      # (B, 8400, num_classes)

        # Confidence & class id
        class_ids = np.argmax(class_scores, axis=-1)             # (B, 8400)
        conf = np.take_along_axis(class_scores, class_ids[..., None], axis=-1)[..., 0]  # (B, 8400)

        # Filter: conf > threshold & class == 0 (person)
        mask = (conf >= conf_threshold) & (class_ids == 0)       # (B, 8400)

        # Scale xywh to original slice resolution
        if orig_shape:
            scale_x = orig_shape[1] / input_shape[1]
            scale_y = orig_shape[0] / input_shape[0]
            xywh[..., 0] *= scale_x
            xywh[..., 1] *= scale_y
            xywh[..., 2] *= scale_x
            xywh[..., 3] *= scale_y

        # Convert xywh → xyxy
        xyxy = np.empty_like(xywh)
        xyxy[..., 0] = xywh[..., 0] - xywh[..., 2] / 2
        xyxy[..., 1] = xywh[..., 1] - xywh[..., 3] / 2
        xyxy[..., 2] = xywh[..., 0] + xywh[..., 2] / 2
        xyxy[..., 3] = xywh[..., 1] + xywh[..., 3] / 2

        # Gather only valid detections using vectorized boolean indexing
        detections_per_slice = []
        for b in range(B):
            m = mask[b]
            if not np.any(m):
                detections_per_slice.append(np.empty((0, 6)))
                continue
            det = np.concatenate(
                [xyxy[b, m], conf[b, m, None], class_ids[b, m, None]], axis=-1
            )
            detections_per_slice.append(det)
        return detections_per_slice


    def _nms_fast(self, detections: np.ndarray, iou_threshold: float) -> np.ndarray:
        """Vectorized Non-Maximum Suppression (pure NumPy, very fast)."""
        if len(detections) == 0:
            return detections

        x1, y1, x2, y2, conf, cls = (
            detections[:, 0],
            detections[:, 1],
            detections[:, 2],
            detections[:, 3],
            detections[:, 4],
            detections[:, 5],
        )

        areas = (x2 - x1) * (y2 - y1)
        order = conf.argsort()[::-1]
        keep = []

        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            inter_w = np.maximum(0.0, xx2 - xx1)
            inter_h = np.maximum(0.0, yy2 - yy1)
            inter = inter_w * inter_h

            iou = inter / (areas[i] + areas[order[1:]] - inter)
            order = order[np.where(iou < iou_threshold)[0] + 1]
        return detections[keep]

    import numpy as np

    def simple_postprocess_nms(
        self,
        output: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45
    ) -> np.ndarray:
        # preds = output.transpose(0, 2, 1)[0]
        preds = output[0].T

        xywh = preds[:, :4]         # (N,4)
        class_scores = preds[:, 4:] # (N, num_classes)

        # argmax across classes and corresponding confidence
        class_ids = np.argmax(class_scores, axis=1)                      # (N,)
        confs = class_scores[np.arange(class_scores.shape[0]), class_ids] # (N,)

        # keep only detections where predicted class == 0 (person) AND conf >= threshold
        mask = (class_ids == 0) & (confs >= conf_threshold)
        if not np.any(mask):
            return np.empty((0, 6))

        xywh = xywh[mask]
        confs = confs[mask]
        cls = np.zeros_like(confs, dtype=np.int32)  # all zeros (person)

        # xywh -> xyxy
        x = xywh[:, 0]; y = xywh[:, 1]; w = xywh[:, 2]; h = xywh[:, 3]
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2

        dets = np.stack([x1, y1, x2, y2, confs, cls], axis=1)

        # Minimal NMS (same pattern as before)
        if dets.shape[0] == 0:
            return dets

        x1 = dets[:, 0]; y1 = dets[:, 1]; x2 = dets[:, 2]; y2 = dets[:, 3]; scores = dets[:, 4]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            if order.size == 1:
                break
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            inter_w = np.maximum(0.0, xx2 - xx1)
            inter_h = np.maximum(0.0, yy2 - yy1)
            inter = inter_w * inter_h

            iou = inter / (areas[i] + areas[order[1:]] - inter)
            keep_mask = np.where(iou < iou_threshold)[0]
            order = order[keep_mask + 1]

        return dets[keep]


    # def infer(self, input_image_buffer):
    #     # Create thread-local shared memory if not exists
    #     if not hasattr(self._thread_local, "shm_ip0_handle"):
    #         thread_id = threading.get_ident()
    #         # Input shared memory
    #         byte_size = input_image_buffer.size * input_image_buffer.itemsize
    #         self._thread_local.shm_ip0_handle = shm.create_shared_memory_region(
    #             f"input0_{thread_id}", f"/input0_{thread_id}", byte_size
    #         )
    #         self.triton_client.register_system_shared_memory(
    #             f"input0_{thread_id}", f"/input0_{thread_id}", byte_size
    #         )

    #         # Output shared memory
    #         self._thread_local.shm_op0_handle = shm.create_shared_memory_region(
    #             f"output0_{thread_id}", f"/output0_{thread_id}", self.output_byte_size
    #         )
    #         self.triton_client.register_system_shared_memory(
    #             f"output0_{thread_id}", f"/output0_{thread_id}", self.output_byte_size
    #         )

    #         # Store input/output placeholders per thread
    #         self._thread_local.inputs, self._thread_local.outputs = self.get_inp_and_out_placeholders()

    #     # Use thread-local shared memory
    #     # input_image_buffer = np.ascontiguousarray(input_image_buffer, dtype=np.float32)
    #     shm.set_shared_memory_region(self._thread_local.shm_ip0_handle, input_values=[input_image_buffer])
    #     byte_size = input_image_buffer.size * input_image_buffer.itemsize
    #     self._thread_local.inputs[0].set_shared_memory(f"input0_{threading.get_ident()}", byte_size)
    #     self._thread_local.outputs[0].set_shared_memory(f"output0_{threading.get_ident()}", self.output_byte_size)

    #     # Inference
    #     results = self.triton_client.infer(
    #         model_name=self.model_name, 
    #         inputs=self._thread_local.inputs,
    #         model_version=self.model_version,
    #         outputs=self._thread_local.outputs
    #     )

    #     # Read output
    #     result = results.get_output('output0')
    #     output0_data = shm.get_contents_as_numpy(
    #         self._thread_local.shm_op0_handle,
    #         utils.triton_to_np_dtype(result.datatype),
    #         result.shape
    #     )
    #     return output0_data

    def infer(self, input_image_buffer, enable_sahi):
        """
        Run inference on one or multiple preprocessed images.
        Supports both single image (3x640x640) and batch (N,3,640,640).
        """
        if input_image_buffer.ndim == 3 and enable_sahi:
            # Convert single image to batch of 1
            input_image_buffer = np.expand_dims(input_image_buffer, axis=0)
            batch_size = input_image_buffer.shape[0]
        else:
            batch_size = 1
            
        byte_size = input_image_buffer.size * input_image_buffer.itemsize
        # Create thread-local shared memory if not exists OR if batch size changed
        if (not hasattr(self._thread_local, "shm_ip0_handle")) or \
        (getattr(self._thread_local, "last_batch_size", None) != batch_size):

            thread_id = threading.get_ident()
            # Clean up old shared memory (if exists)
            if hasattr(self._thread_local, "shm_ip0_handle"):
                try:
                    self.triton_client.unregister_system_shared_memory(f"input0_{thread_id}")
                    self.triton_client.unregister_system_shared_memory(f"output0_{thread_id}")
                    shm.destroy_shared_memory_region(self._thread_local.shm_ip0_handle)
                    shm.destroy_shared_memory_region(self._thread_local.shm_op0_handle)
                except Exception:
                    pass

            # Input shared memory (for the full batch)
            self._thread_local.shm_ip0_handle = shm.create_shared_memory_region(
                f"input0_{thread_id}", f"/input0_{thread_id}", byte_size
            )
            self.triton_client.register_system_shared_memory(
                f"input0_{thread_id}", f"/input0_{thread_id}", byte_size
            )

            # Output shared memory (keep your existing output size)
            self._thread_local.shm_op0_handle = shm.create_shared_memory_region(
                f"output0_{thread_id}", f"/output0_{thread_id}", self.output_byte_size*batch_size
            )
            self.triton_client.register_system_shared_memory(
                f"output0_{thread_id}", f"/output0_{thread_id}", self.output_byte_size*batch_size
            )

            # Store input/output placeholders per thread
            self._thread_local.inputs, self._thread_local.outputs = self.get_inp_and_out_placeholders(input_image_buffer)
            self._thread_local.last_batch_size = batch_size

        # Write batched input data to shared memory
        shm.set_shared_memory_region(self._thread_local.shm_ip0_handle, input_values=[input_image_buffer])
        self._thread_local.inputs[0].set_shared_memory(
            f"input0_{threading.get_ident()}",
            byte_size
        )
        self._thread_local.outputs[0].set_shared_memory(
            f"output0_{threading.get_ident()}",
            self.output_byte_size*batch_size
        )

        # Inference call
        results = self.triton_client.infer(
            model_name=self.model_name, 
            inputs=self._thread_local.inputs,
            model_version=self.model_version,
            outputs=self._thread_local.outputs
        )

        # Read output
        result = results.get_output('output0')
        output0_data = shm.get_contents_as_numpy(
            self._thread_local.shm_op0_handle,
            utils.triton_to_np_dtype(result.datatype),
            result.shape
        )

        return output0_data


    def infer_sahi(
    self,
    frame,
    iou_threshold: float = 0.45,
    slice_height: int = 640,
    slice_width: int = 640,
    overlap_ratio: float = 0.2,
    conf_threshold: float = 0.25,
):
        """Run SAHI (Slicing Aided Hyper Inference) using batched Triton inference."""
        img_height, img_width = frame.shape[:2]
        stride_height = int(slice_height * (1 - overlap_ratio))
        stride_width = int(slice_width * (1 - overlap_ratio))

        slice_images, slice_positions = [], []
        for y in range(0, img_height, stride_height):
            for x in range(0, img_width, stride_width):
                y_end = min(y + slice_height, img_height)
                x_end = min(x + slice_width, img_width)
                y_start = max(0, y_end - slice_height)
                x_start = max(0, x_end - slice_width)

                slice_img = frame[y_start:y_end, x_start:x_end]
                slice_images.append(self.preprocess(slice_img))
                slice_positions.append((x_start, y_start))

        if not slice_images:
            return np.empty((0, 6))


        batch_input = np.concatenate(slice_images, axis=0)
        # print("batch size is : ", batch_input.shape[0])

 
        batch_output = self.infer(batch_input, enable_sahi = True)  # (B, 84, 8400)


        detections_all = self.postprocess(
            batch_output,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            orig_shape=(slice_height, slice_width),
            input_shape=(640, 640),
        )
        max_dets = max(det.shape[0] for det in detections_all)
        if max_dets == 0:
            return np.empty((0, 6))

        B = len(detections_all)
        padded = np.zeros((B, max_dets, 6), dtype=np.float32)
        mask = np.zeros((B, max_dets), dtype=bool)
        for i, det in enumerate(detections_all):
            n = det.shape[0]
            padded[i, :n] = det
            mask[i, :n] = True

        # Offsets as (B, 1, 4) for vectorized addition
        offsets = np.array([[x, y, x, y] for x, y in slice_positions], dtype=np.float32).reshape(B, 1, 4)

        # Add offsets in one broadcasted op
        padded[:, :, :4] += offsets

        # Flatten back and filter valid entries
        valid = mask.flatten()
        flat_dets = padded.reshape(-1, 6)[valid]

        return self._nms_fast(flat_dets, iou_threshold)



    
    # def infer_sahi(self, frame,
    #                iou_threshold: float = 0.45, slice_height: int = 640,
    #                slice_width: int = 640, overlap_ratio: float = 0.2):
    #     """Run SAHI (Slicing Aided Hyper Inference) for dense object detection"""
    #     img_height, img_width = frame.shape[:2]
    #     # Calculate stride based on overlap ratio
    #     stride_height = int(slice_height * (1 - overlap_ratio))
    #     stride_width = int(slice_width * (1 - overlap_ratio))
        
    #     all_detections = []

        
    #     # Generate slices
    #     for y in range(0, img_height, stride_height):
    #         for x in range(0, img_width, stride_width):
    #             # Calculate slice boundaries
    #             y_end = min(y + slice_height, img_height)
    #             x_end = min(x + slice_width, img_width)
                
    #             # Adjust start if we're at the edge
    #             y_start = max(0, y_end - slice_height)
    #             x_start = max(0, x_end - slice_width)
                
    #             # Extract slice
    #             slice_img = frame[y_start:y_end, x_start:x_end]
    #             input_image_buffer = self.preprocess(slice_img)
    #             slice_detections = self.infer(input_image_buffer)
    #             valid_detection = self.postprocess(
    #                                         slice_detections,
    #                                         conf_threshold=0.25,
    #                                         iou_threshold=iou_threshold,
    #                                         orig_shape=(slice_width, slice_height),
    #                                         input_shape=(640, 640))
    #             valid_detection[:, :4] += np.array([x_start, y_start, x_start, y_start])
    #             all_detections.append(valid_detection)
    #         # Add offset to map to original image coordinates
        
        
    #     # Apply NMS on all detections from all slices
    #     if all_detections:
    #         all_detections = np.vstack(all_detections)
    #     else:
    #         return np.empty((0, 6))
        
    #     # all_detections = self.non_max_suppression(all_detections, iou_threshold)
    #     all_detections = self._nms_fast(all_detections, iou_threshold)
    #     return all_detections

    def infer_frame(self, frame, iou_threshold: float = 0.45):
        input_image_buffer = self.preprocess(frame)
        frame_detections = self.infer(input_image_buffer, enable_sahi = False)
        all_detections = self.simple_postprocess_nms(output = frame_detections)
        # valid_detection = self.postprocess(
        #                     frame_detections,
        #                     conf_threshold=0.25,
        #                     iou_threshold=iou_threshold,
        #                     orig_shape=None,
        #                     input_shape=(640, 640))
        # all_detections = self._nms_fast(valid_detection[0], iou_threshold)
        # all_detections = []
        return all_detections



    # def __call__(self, input_image_buffer):
    #     """
    #     put the input image array in to the shared memory
    #     Perform the the inference by sending the request
    #     Get the results from the output shared memory handle
    #     """
    #     shm.set_shared_memory_region(self.shm_ip0_handle, [input_image_buffer])
    #     byte_size = input_image_buffer.size * input_image_buffer.itemsize
    #     self.inputs[0].set_shared_memory(f"input0_data{self.mem_region_id}", byte_size)
    #     self.outputs[0].set_shared_memory(f"output0_data{self.mem_region_id}", self.output_byte_size)
    #     results = self.triton_client.infer(model_name=self.model_name, inputs=self.inputs,
    #                                        model_version=self.model_version, outputs=self.outputs)

    #     result = results.get_output('output0')

    #     output0_data = shm.get_contents_as_numpy(self.shm_op0_handle, utils.triton_to_np_dtype(result.datatype), result.shape)
    #     return output0_data

    def unregister_shared_memory(self):
        """
        Unregisters shared memory if the present in the particular memory region id
        """
        self.triton_client.unregister_system_shared_memory(f"output0_data{self.mem_region_id}")
        self.triton_client.unregister_system_shared_memory(f"input0_data{self.mem_region_id}")

    def create_and_register_memory_region(self):
        """
        Create inputs and outputs shared memory handles and register them with triton inference server
        """

        """
        batch_array: preprocessed image (numpy array)
        """
        # Create Output0 and in Shared Memory and store shared memory handles
        shm_op0_handle = shm.create_shared_memory_region(
            f"output0_data{self.mem_region_id}", f"/output0_simple{self.mem_region_id}", self.output_byte_size
        )

        # Register Output0  shared memory with Triton Server
        self.triton_client.register_system_shared_memory(
            f"output0_data{self.mem_region_id}", f"/output0_simple{self.mem_region_id}", self.output_byte_size
        )

        # Create Input0 in Shared Memory and store shared memory handles
        shm_ip0_handle = shm.create_shared_memory_region(
            f"input0_data{self.mem_region_id}", f"/input0_simple{self.mem_region_id}", self.input_byte_size
        )

        # Register Input0 shared memory with Triton Server
        self.triton_client.register_system_shared_memory(
            f"input0_data{self.mem_region_id}", f"/input0_simple{self.mem_region_id}", self.input_byte_size
        )

        return shm_op0_handle, shm_ip0_handle

    @staticmethod
    def get_inp_and_out_placeholders(input_image_buffer):
        inputs1, outputs1 = [], []
        inputs1.append(grpcclient.InferInput('images', input_image_buffer.shape, "FP32"))
        outputs1.append(grpcclient.InferRequestedOutput('output0'))
        return inputs1, outputs1
    

    def cleanup(self):
        if hasattr(self._thread_local, "shm_ip0_handle"):
            thread_id = threading.get_ident()

            try:
                self.triton_client.unregister_system_shared_memory(f"input0_{thread_id}")
                self.triton_client.unregister_system_shared_memory(f"output0_{thread_id}")
            except Exception as e:
                print("Unregister error:", e)

            try:

                self._thread_local.shm_ip0_handle.close()
                self._thread_local.shm_op0_handle.close()
            except Exception as e:
                print("Close error:", e)

            try:

                self._thread_local.shm_ip0_handle.unlink()
                self._thread_local.shm_op0_handle.unlink()
            except Exception as e:
                print("Unlink error:", e)

            try:
                shm.destroy_shared_memory_region(self._thread_local.shm_ip0_handle)
                shm.destroy_shared_memory_region(self._thread_local.shm_op0_handle)
            except:
                pass

            del self._thread_local.shm_ip0_handle
            del self._thread_local.shm_op0_handle
            del self._thread_local.inputs
            del self._thread_local.outputs

        
    # def cleanup(self):
    #     print('Starting the cleanup process')
    #     if self.triton_client is not None:
    #         print("inside unregister shared memory")
    #         print(self.triton_client.get_system_shared_memory_status())
    #         self.unregister_shared_memory()

    #     if self.shm_ip0_handle is not None:
    #         print("Number of shared memory regions: ",len(shm.mapped_shared_memory_regions()))
    #         shm.destroy_shared_memory_region(self.shm_ip0_handle)

    #     if self.shm_op0_handle is not None:
    #         shm.destroy_shared_memory_region(self.shm_op0_handle)
    #         print("Number of shared memory regions after destroy: ",len(shm.mapped_shared_memory_regions()))

    #     print("Closing the triton client")
    #     self.triton_client.close()
    #     print("After closing triton client")
    #     print('Completed the cleanup process')